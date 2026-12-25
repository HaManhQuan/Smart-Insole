/**
 * apiService.js — FastAPI Client
 * ================================
 * Axios wrapper gọi tất cả REST endpoints + WebSocket helper.
 *
 * Dùng trong components và hooks:
 *   import api from './apiService'
 *   const patient = await api.patients.create({...})
 *   const ws = api.ws.connect(sessionId, onMessage)
 */

import axios from 'axios'
import { Preferences } from '@capacitor/preferences'

// ---------------------------------------------------------------------------
// Địa chỉ server
// ---------------------------------------------------------------------------
// Web: cố định lúc build (VITE_API_URL).
// App điện thoại: người dùng nhập địa chỉ server (vd http://192.168.1.10:8100) trong màn hình
// Cài đặt, lưu trên máy → đổi từ laptop sang cloud không cần build lại app.

const API_PREFIX      = '/api/v1'
const SERVER_URL_KEY  = 'serverUrl'
const DEFAULT_API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8100/api/v1'

let apiUrl = DEFAULT_API_URL

/** Chuẩn hoá địa chỉ người dùng nhập: thêm http://, bỏ "/" cuối, thêm /api/v1. */
export function normalizeServerUrl(input) {
  let u = (input || '').trim().replace(/\/+$/, '')
  if (!u) return null
  if (!/^https?:\/\//i.test(u)) u = `http://${u}`
  if (!u.endsWith(API_PREFIX)) u += API_PREFIX
  return u
}

/** Gọi 1 lần khi app khởi động: đọc địa chỉ server đã lưu. */
export async function loadServerUrl() {
  const { value } = await Preferences.get({ key: SERVER_URL_KEY })
  if (value) apiUrl = value
  return value
}

/** Lưu địa chỉ server mới (đã chuẩn hoá). */
export async function saveServerUrl(input) {
  const u = normalizeServerUrl(input)
  if (!u) throw new Error('Địa chỉ server không hợp lệ')
  await Preferences.set({ key: SERVER_URL_KEY, value: u })
  apiUrl = u
  return u
}

export const getApiUrl     = () => apiUrl
const getBackendRoot       = () => apiUrl.replace(/\/api\/v1$/, '')
const getWsUrl             = () => apiUrl.replace(/^http/, 'ws')   // http→ws, https→wss

/** Thử kết nối server (dùng ở màn hình Cài đặt). url bỏ trống = server hiện tại. */
// timeout rộng: chạy không Docker thì /health chờ InfluxDB (không có) hết hạn mới trả lời (~3 s)
export async function pingServer(input = null, timeout = 15000) {
  const root = (input ? normalizeServerUrl(input) : apiUrl).replace(/\/api\/v1$/, '')
  const res = await axios.get(`${root}/health`, { timeout })
  return res.data
}

// ---------------------------------------------------------------------------
// Axios instance
// ---------------------------------------------------------------------------

const http = axios.create({
  timeout: 10_000,
  headers: { 'Content-Type': 'application/json' },
})

// ---------------------------------------------------------------------------
// Interceptors
// ---------------------------------------------------------------------------

// Token đăng nhập của app điện thoại (mobile/account.js đặt vào); web bác sĩ không dùng → để trống
let authToken = null
export function setAuthToken(token) { authToken = token || null }

// Request: gắn token (nếu có), log trong dev
http.interceptors.request.use((config) => {
  if (!config.baseURL) config.baseURL = apiUrl
  if (authToken) config.headers.Authorization = `Bearer ${authToken}`
  if (import.meta.env.DEV) {
    console.log(`[API] ${config.method?.toUpperCase()} ${config.url}`)
  }
  return config
})

// Response: chuẩn hóa lỗi
http.interceptors.response.use(
  (res) => res.data,
  (err) => {
    const status  = err.response?.status
    const raw     = err.response?.data?.detail || err.response?.data?.error || err.message
    // 422: FastAPI trả danh sách lỗi từng trường
    const detail  = Array.isArray(raw) ? raw.map((e) => e.msg?.replace(/^Value error, /, '')).join('; ') : raw
    const message = `[${status ?? 'Network'}] ${detail}`
    console.error('[API Error]', message)
    return Promise.reject(Object.assign(new Error(message), { status, detail }))
  },
)

// ---------------------------------------------------------------------------
// Patients
// ---------------------------------------------------------------------------

const patients = {
  /**
   * Tạo bệnh nhân mới.
   * @param {{ full_name, birth_year, gender, phone?, notes? }} data
   * @returns {Promise<PatientResponse>}
   */
  create: (data) => http.post('/patients', data),

  /**
   * Danh sách bệnh nhân (phân trang).
   * @param {{ page?, per_page?, search? }} params
   */
  list: (params = {}) => http.get('/patients', { params }),

  /**
   * Chi tiết 1 bệnh nhân.
   * @param {number} id
   */
  get: (id) => http.get(`/patients/${id}`),

  /**
   * Lịch sử phiên khám của bệnh nhân.
   * @param {number} id
   * @param {number} limit
   */
  sessions: (id, limit = 10) => http.get(`/patients/${id}/sessions`, { params: { limit } }),
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

const sessions = {
  /**
   * Bắt đầu phiên khám mới.
   * @param {{ patient_id, notes? }} data
   */
  create: (data) => http.post('/sessions', data),

  /**
   * Chi tiết phiên.
   * @param {number} id
   */
  get: (id) => http.get(`/sessions/${id}`),

  /**
   * Kết thúc phiên + nhận chẩn đoán tổng hợp.
   * @param {number} id
   * @param {{ notes?, walk_speed_mps? }} data  walk_speed_mps: tốc độ đi 10 m (m/s), có thì dùng mô hình kết hợp
   * @returns {Promise<SessionDiagnosis>}
   */
  end: (id, data = {}) => http.patch(`/sessions/${id}/end`, data),

  /**
   * Ghi 1 window sensor vào InfluxDB.
   * Dùng khi không dùng WebSocket.
   * @param {number} id
   * @param {SensorWindow} window
   */
  ingestWindow: (id, window) => http.post(`/sessions/${id}/data`, window),

  /**
   * Lịch sử predict của phiên.
   * @param {number} id
   */
  predictions: (id) => http.get(`/sessions/${id}/predictions`),

  /**
   * Chẩn đoán tổng hợp (sau khi session kết thúc).
   * @param {number} id
   */
  diagnosis: (id) => http.get(`/sessions/${id}/diagnosis`),
}

// ---------------------------------------------------------------------------
// Predictions
// ---------------------------------------------------------------------------

const predictions = {
  /**
   * Predict 1 window qua REST (thay thế khi không dùng WebSocket).
   * @param {{ session_id, window: SensorWindow }} data
   * @returns {Promise<PredictionResponse>}
   */
  predict: (data) => http.post('/predict', data),

  /**
   * Thông tin model đang chạy.
   * @returns {Promise<ModelInfo>}
   */
  modelInfo: () => http.get('/model/info'),
}

// ---------------------------------------------------------------------------
// Tài khoản và nhóm gia đình (app điện thoại, cần đăng nhập)
// ---------------------------------------------------------------------------

const auth = {
  register: (data) => http.post('/auth/register', data),   // { phone, display_name, password }
  login:    (data) => http.post('/auth/login', data),      // { phone, password }
  logout:   () => http.post('/auth/logout'),
  me:       () => http.get('/auth/me'),                    // { user, family | null }
}

const families = {
  create:        (name) => http.post('/families', { name }),
  join:          (code) => http.post('/families/join', { code }),
  newCode:       () => http.post('/families/me/invite-code'),
  removeMember:  (userId) => http.delete(`/families/me/members/${userId}`),
  patients:      () => http.get('/families/me/patients'),
  createPatient: (data) => http.post('/families/me/patients', data),
  updatePatient: (id, data) => http.patch(`/families/me/patients/${id}`, data),
  deletePatient: (id) => http.delete(`/families/me/patients/${id}`),
  attach:        (patients) => http.post('/families/me/patients/attach', { patients }),   // [{id, full_name, birth_year}]
  sessions:      (id, limit = 30) => http.get(`/families/me/patients/${id}/sessions`, { params: { limit } }),
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

const health = {
  check: () => http.get('/health', { baseURL: getBackendRoot() }),
}

// ---------------------------------------------------------------------------
// WebSocket helper
// ---------------------------------------------------------------------------

/**
 * WSConnection — quản lý 1 WebSocket session.
 *
 * Dùng:
 *   const conn = ws.connect(sessionId, {
 *     onWindowResult: (pred) => updateChart(pred),
 *     onDiagnosis:    (diag) => showResult(diag),
 *     onError:        (msg)  => alert(msg),
 *     onClose:        ()     => setConnected(false),
 *   })
 *
 *   // Gửi sample BLE
 *   conn.sendSample({ s1, s2, s3, s4, ts })
 *
 *   // Kết thúc session
 *   conn.endSession({ walk_speed_mps: 1.05 })   // tốc độ đi 10 m, có thể bỏ trống
 *
 *   // Đóng
 *   conn.close()
 */
class WSConnection {
  constructor(sessionId, callbacks = {}) {
    this._sessionId = sessionId
    this._callbacks = callbacks
    this._socket    = null
    this._isOpen    = false

    const url = `${getWsUrl()}/ws/session/${sessionId}`
    this._socket = new WebSocket(url)

    this._socket.onopen = () => {
      if (authToken) this._send('auth', { token: authToken })   // phải là message đầu tiên
      this._isOpen = true
      console.log(`[WS] Connected: session=${sessionId}`)
    }

    this._socket.onmessage = (event) => {
      try {
        const { type, payload } = JSON.parse(event.data)
        this._dispatch(type, payload)
      } catch (err) {
        console.warn('[WS] Parse error:', err)
      }
    }

    this._socket.onerror = (err) => {
      console.error('[WS] Error:', err)
      callbacks.onError?.('WebSocket error')
    }

    this._socket.onclose = (event) => {
      this._isOpen = false
      console.log(`[WS] Closed: code=${event.code}`)
      callbacks.onClose?.()
    }
  }

  /**
   * Gửi 1 ADC sample từ BLE lên backend.
   * @param {{ s1, s2, s3, s4, ts }} sample
   */
  sendSample({ s1, s2, s3, s4, ts }) {
    if (!this._isOpen) return
    this._send('sensor_sample', { s1, s2, s3, s4, ts })
  }

  /**
   * Báo hiệu kết thúc session — backend sẽ flush và trả về diagnosis.
   * @param {{ notes?, walk_speed_mps? }} payload
   */
  endSession(payload = {}) {
    if (!this._isOpen) return
    this._send('session_end', payload)
  }

  /** Đóng WebSocket. */
  close() {
    if (this._socket) {
      this._socket.close()
      this._socket = null
    }
  }

  get isOpen() { return this._isOpen }

  _send(type, payload) {
    if (this._socket?.readyState === WebSocket.OPEN) {
      this._socket.send(JSON.stringify({ type, payload }))
    }
  }

  _dispatch(type, payload) {
    switch (type) {
      case 'window_result':
        this._callbacks.onWindowResult?.(payload)
        break
      case 'diagnosis':
        this._callbacks.onDiagnosis?.(payload)
        break
      case 'error':
        console.error('[WS] Server error:', payload.message)
        this._callbacks.onError?.(payload.message)
        break
      default:
        console.warn('[WS] Unknown message type:', type)
    }
  }
}

const ws = {
  /**
   * Tạo WebSocket connection mới cho 1 session.
   * @param {number} sessionId
   * @param {{ onWindowResult, onDiagnosis, onError, onClose }} callbacks
   * @returns {WSConnection}
   */
  connect: (sessionId, callbacks) => new WSConnection(sessionId, callbacks),
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

const api = { patients, sessions, predictions, auth, families, health, ws }
export default api

// Named exports để dùng trực tiếp nếu cần
export { patients, sessions, predictions, auth, families, health, ws, WSConnection }
