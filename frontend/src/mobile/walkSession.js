/**
 * walkSession.js — Điều khiển 1 lần đo trên app điện thoại (nằm ngoài React).
 *
 *   connecting → countdown (3-2-1) → walking (WALK_SEC, tự dừng) → analyzing → done
 *                                                     ↘ error (mất kết nối, không có dữ liệu...)
 *
 * Chỉ gửi mẫu lên server trong lúc "walking": lúc kết nối và đếm ngược người dùng còn đứng yên.
 * Có tốc độ đi 10 m (đo ở màn hình trước) thì gửi kèm walk_speed_mps khi kết thúc.
 * Kết thúc: gửi session_end qua WebSocket, chờ "diagnosis"; WebSocket không trả lời thì
 * gọi PATCH /sessions/{id}/end (backend idempotent).
 */

import api from '../services/apiService'
import bleService, { BLEStatus } from '../services/bleServices'
import { endPayload } from '../services/walkSpeed'
import { speak, vibrate, keepScreenOn } from './feedback'

export const WALK_SEC = 60
export const MIN_WALK_SEC = 30          // mất kết nối sau mốc này → vẫn phân tích phần đã đo
const COUNTDOWN_SEC = 3
const NO_DATA_TIMEOUT_MS = 5000
const DIAGNOSIS_TIMEOUT_MS = 20000
const FS = 50

export class WalkSession {
  /**
   * @param {number} patientId
   * @param {(state) => void} onChange
   * @param {{ mock?: boolean, walkSpeed?: number|null }} options
   *   mock: giả lập lót giày (chỉ để thử giao diện trên trình duyệt)
   *   walkSpeed: tốc độ đi 10 m (m/s) đo trước đó, gửi kèm khi kết thúc phiên
   */
  constructor(patientId, onChange, { mock = false, walkSpeed = null } = {}) {
    this.patientId = patientId
    this.onChange = onChange
    this.mock = mock
    this.walkSpeed = walkSpeed
    this.state = { phase: 'connecting', countdown: COUNTDOWN_SEC, elapsed: 0, total: WALK_SEC,
                   message: 'Đang kết nối lót giày…', diagnosis: null, sessionId: null }
    this._ws = null
    this._timers = []
    this._forward = false
    this._samples = 0
    this._finished = false
    this._cancelled = false
  }

  _set(patch) {
    this.state = { ...this.state, ...patch }
    this.onChange?.(this.state)
  }

  _later(fn, ms) { const t = setTimeout(fn, ms); this._timers.push(t); return t }
  _every(fn, ms) { const t = setInterval(fn, ms); this._timers.push(t); return t }
  _clearTimers() { this._timers.forEach((t) => { clearTimeout(t); clearInterval(t) }); this._timers = [] }

  async start() {
    keepScreenOn(true)
    try {
      const sess = await api.sessions.create({ patient_id: this.patientId, notes: 'app điện thoại' })
      this._set({ sessionId: sess.id })
      this._ws = api.ws.connect(sess.id, {
        onDiagnosis: (d) => this._done(d),
        onError: (msg) => console.warn('[walk] WS', msg),
      })
      if (this._cancelled) return
      await this._connectInsole()
      if (this._cancelled) return
      this._watchNoData()
      this._countdown()
    } catch (err) {
      if (!this._cancelled) this._fail(friendlyError(err))
    }
  }

  async _connectInsole() {
    const onSample = (s) => {
      this._samples++
      if (this._forward) this._ws?.sendSample(s)
    }
    const onStatus = (st) => {
      if (this._stopped) return              // ngắt do chính app chủ động → bỏ qua
      if (st === BLEStatus.DISCONNECTED && this.state.phase === 'walking') this._lostConnection()
    }
    if (this.mock) { this._startMock(onSample); return }
    await bleService.connect(onSample, onStatus, { useLast: true })
  }

  _watchNoData() {
    this._later(() => {
      if (this._samples === 0 && !this._cancelled)
        this._fail('Lót giày chưa gửi dữ liệu. Hãy kiểm tra công tắc và pin của lót giày.')
    }, NO_DATA_TIMEOUT_MS)
  }

  _countdown() {
    this._set({ phase: 'countdown', countdown: COUNTDOWN_SEC, message: '' })
    speak('Chuẩn bị')
    let n = COUNTDOWN_SEC
    const t = this._every(() => {
      n -= 1
      if (n > 0) { this._set({ countdown: n }); return }
      clearInterval(t)
      this._walk()
    }, 1000)
  }

  _walk() {
    this._forward = true
    const t0 = Date.now()
    this._set({ phase: 'walking', elapsed: 0 })
    vibrate(500)
    speak('Bắt đầu đi bộ')
    this._every(() => {
      const elapsed = Math.min(WALK_SEC, Math.floor((Date.now() - t0) / 1000))
      if (elapsed !== this.state.elapsed) {
        this._set({ elapsed })
        if (elapsed === WALK_SEC - 30) speak('Còn ba mươi giây')
        if (elapsed === WALK_SEC - 10) speak('Còn mười giây')
      }
      if (elapsed >= WALK_SEC) this._finish(true)
    }, 250)
  }

  _lostConnection() {
    if (this.state.elapsed >= MIN_WALK_SEC) { this._finish(false); return }
    this._fail('Mất kết nối với lót giày. Hãy để điện thoại gần chân hơn và đo lại.')
  }

  _finish(completed) {
    if (this._finished) return
    this._finished = true
    this._forward = false
    this._clearTimers()
    this._stopInsole()
    vibrate(800)
    speak(completed ? 'Đã xong. Bạn có thể dừng lại.' : 'Đã dừng đo.')
    this._set({ phase: 'analyzing', message: 'Đang phân tích dáng đi…' })
    if (this._ws?.isOpen) {
      this._ws.endSession(endPayload(this.walkSpeed))
      this._later(() => this._finishViaRest(), DIAGNOSIS_TIMEOUT_MS)
    } else {
      this._finishViaRest()
    }
  }

  async _finishViaRest() {
    if (this.state.diagnosis) return
    try {
      this._done(await api.sessions.end(this.state.sessionId, endPayload(this.walkSpeed)))
    } catch (err) {
      this._fail(`Không nhận được kết quả từ máy chủ. ${friendlyError(err)}`)
    }
  }

  _done(diagnosis) {
    if (this.state.diagnosis || this._cancelled) return
    this._clearTimers()
    this._ws?.close()
    keepScreenOn(false)
    this._set({ phase: 'done', diagnosis })
  }

  _fail(message) {
    this._forward = false
    this._clearTimers()
    this._stopInsole()
    this._ws?.close()
    keepScreenOn(false)
    vibrate(300)
    this._set({ phase: 'error', message })
  }

  /** Người dùng bấm Huỷ. */
  cancel() {
    this._cancelled = true
    this._forward = false
    this._clearTimers()
    this._stopInsole()
    this._ws?.close()
    keepScreenOn(false)
    const id = this.state.sessionId
    if (id && !this.state.diagnosis) api.sessions.end(id).catch(() => {})   // đóng phiên dở dang
  }

  _stopInsole() {
    if (this._stopped) return
    this._stopped = true
    if (this.mock) { clearInterval(this._mockTimer); return }
    bleService.disconnect()
  }

  // Giả lập dáng đi: gót chạm (S4) → bàn chân (S1, S3) → mũi (S2), chu kỳ ~1,1 s, 50 Hz
  _startMock(onSample) {
    let i = 0
    this._mockTimer = setInterval(() => {
      const ph = ((i++ / FS) % 1.1) / 1.1
      const bump = (c, w) => Math.max(0, 1 - Math.abs(ph - c) / w)
      const mv = (v) => Math.round(200 + 2600 * v + 40 * Math.random())
      onSample({ s1: mv(bump(0.35, 0.15)), s2: mv(bump(0.5, 0.1)), s3: mv(bump(0.3, 0.15)),
                 s4: mv(bump(0.1, 0.12)), ts: Date.now() })
    }, 1000 / FS)
  }
}

function friendlyError(err) {
  if (err?.status === 401) return 'Phiên đăng nhập đã hết hạn. Hãy về trang đầu để đăng nhập lại.'
  if (typeof err?.detail === 'string' && err.status) return err.detail
  const m = err?.message ?? String(err)
  if (/Network|timeout|ECONN|Failed to fetch/i.test(m))
    return 'Không kết nối được máy chủ. Kiểm tra Wi-Fi và địa chỉ máy chủ trong Cài đặt.'
  if (/Bluetooth/i.test(m)) return m
  if (/cancel/i.test(m)) return 'Chưa chọn lót giày.'
  return m
}
