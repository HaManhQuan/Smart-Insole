/**
 * Đi 10 mét: người nhà bấm "Bắt đầu" khi người đo bước qua vạch đầu, "Đến đích" khi qua vạch cuối.
 * Tốc độ đi (m/s) gửi kèm lần đo 60 giây → backend dùng mô hình kết hợp lót giày + tốc độ.
 * Bỏ qua được: khi đó chỉ dùng lót giày.
 */
import { useEffect, useRef, useState } from 'react'
import { Screen, BigButton, Message, C } from '../ui'
import { speak, vibrate } from '../feedback'
import { speedFromSeconds, fmtNum, WALK_DISTANCE_M } from '../../services/walkSpeed'

const STEPS = [
  `Đánh dấu 2 vạch cách nhau ${WALK_DISTANCE_M} mét trên đường bằng phẳng.`,
  'Người được đo đứng trước vạch đầu vài bước, rồi đi như bình thường.',
  'Người nhà bấm “Bắt đầu” khi chân bước qua vạch đầu, bấm “Đến đích” khi qua vạch cuối.',
]

export default function SpeedScreen({ profile, onBack, onDone }) {
  const [phase, setPhase] = useState('intro')      // intro | timing | result
  const [elapsed, setElapsed] = useState(0)
  const [seconds, setSeconds] = useState(null)
  const t0 = useRef(0)

  useEffect(() => {
    if (phase !== 'timing') return
    const t = setInterval(() => setElapsed((Date.now() - t0.current) / 1000), 100)
    return () => clearInterval(t)
  }, [phase])

  function start() {
    t0.current = Date.now()
    setElapsed(0)
    setPhase('timing')
    vibrate(300)
    speak('Bắt đầu')
  }

  function finish() {
    const sec = (Date.now() - t0.current) / 1000
    setSeconds(sec)
    setPhase('result')
    vibrate(500)
    const v = speedFromSeconds(sec)
    speak(v ? `Hết ${fmtNum(sec, 1)} giây` : 'Thời gian chưa hợp lệ, hãy đo lại')
  }

  if (phase === 'timing') {
    return (
      <Screen footer={<BigButton kind="plain" onClick={() => setPhase('intro')}>Huỷ, đo lại từ đầu</BigButton>}>
        <div style={center}>
          <Message color={C.text}><b>Đang tính giờ…</b></Message>
          <div style={{ fontSize: 120, fontWeight: 800, lineHeight: 1, fontVariantNumeric: 'tabular-nums' }}>
            {fmtNum(elapsed, 1)}
          </div>
          <div style={{ fontSize: 24, color: C.muted }}>giây</div>
          <BigButton onClick={finish}
            style={{ minHeight: 160, fontSize: 36, background: C.green, borderColor: C.green, marginTop: 16 }}>
            ■ Đến đích
          </BigButton>
        </div>
      </Screen>
    )
  }

  if (phase === 'result') {
    const v = speedFromSeconds(seconds)
    return (
      <Screen title="Đi 10 mét"
        footer={<>
          {v && <BigButton onClick={() => onDone(v)} style={{ minHeight: 88, fontSize: 28 }}>
            Tiếp tục: đi bộ 60 giây
          </BigButton>}
          <BigButton kind={v ? 'secondary' : 'primary'} onClick={() => setPhase('intro')}>Đo lại 10 mét</BigButton>
          {!v && <BigButton kind="plain" onClick={() => onDone(null)}>Bỏ qua bước này</BigButton>}
        </>}>
        <div style={center}>
          {v ? (<>
            <Message color={C.text}>Đi hết</Message>
            <div style={{ fontSize: 96, fontWeight: 800, lineHeight: 1 }}>{fmtNum(seconds, 1)}</div>
            <Message color={C.text}>giây</Message>
            <Message>Tốc độ: {fmtNum(v)} mét/giây</Message>
          </>) : (
            <Message color={C.text}>
              Thời gian {fmtNum(seconds, 1)} giây chưa hợp lệ (bấm nhầm?). Hãy đo lại.
            </Message>
          )}
        </div>
      </Screen>
    )
  }

  return (
    <Screen title="Bước 1: Đi 10 mét" onBack={onBack}
      footer={<>
        <BigButton onClick={start} style={{ minHeight: 88, fontSize: 30 }}>▶ Bắt đầu</BigButton>
        <BigButton kind="plain" onClick={() => onDone(null)}>Bỏ qua bước này</BigButton>
      </>}>
      <p style={{ fontSize: 22, margin: 0 }}>Đo tốc độ đi của <b>{profile.full_name}</b> giúp kết quả chính xác hơn.</p>
      <ol style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: 14 }}>
        {STEPS.map((t, i) => (
          <li key={i} style={{ display: 'flex', gap: 14, alignItems: 'flex-start' }}>
            <span style={num}>{i + 1}</span>
            <span style={{ fontSize: 24 }}>{t}</span>
          </li>
        ))}
      </ol>
    </Screen>
  )
}

const center = { flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12 }
const num = {
  width: 44, height: 44, borderRadius: 22, background: C.primary, color: '#fff', fontWeight: 800, fontSize: 24,
  display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
}
