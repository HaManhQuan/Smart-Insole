/**
 * Đang đo: kết nối → đếm ngược → đồng hồ lớn + vòng tiến độ → đang phân tích.
 * Tự dừng sau WALK_SEC giây; nút Huỷ có hỏi lại để tránh bấm nhầm.
 */
import { useEffect, useRef, useState } from 'react'
import { Screen, BigButton, Message, ConfirmDialog, C } from '../ui'
import { WalkSession, WALK_SEC } from '../walkSession'

export default function WalkScreen({ profile, walkSpeed, mock, onDone, onExit }) {
  const [state, setState] = useState(null)
  const [askCancel, setAskCancel] = useState(false)
  const sessionRef = useRef(null)

  // Tạo 1 lần đo duy nhất (React StrictMode chạy effect 2 lần ở chế độ dev → giữ trong ref)
  useEffect(() => {
    if (!sessionRef.current) {
      sessionRef.current = new WalkSession(profile.id, setState, { mock, walkSpeed })
      setState(sessionRef.current.state)
      sessionRef.current.start()
    }
  }, [profile.id, mock, walkSpeed])

  useEffect(() => {
    if (state?.phase === 'done') onDone(state.diagnosis)
  }, [state, onDone])

  function cancel() {
    sessionRef.current?.cancel()
    onExit()
  }

  if (!state) return null
  const { phase } = state

  if (phase === 'error') {
    return (
      <Screen title="Chưa đo được"
        footer={<>
          <BigButton onClick={() => { sessionRef.current = null; setState(null); onExit('retry') }}>Đo lại</BigButton>
          <BigButton kind="secondary" onClick={() => onExit()}>Về trang đầu</BigButton>
        </>}>
        <div style={{ ...bigIcon, color: C.amber, borderColor: C.amber }}>!</div>
        <Message color={C.text}>{state.message}</Message>
      </Screen>
    )
  }

  const canCancel = phase !== 'analyzing'
  return (
    <Screen
      footer={canCancel && <BigButton kind="danger" onClick={() => setAskCancel(true)}>Huỷ đo</BigButton>}
    >
      <div style={center}>
        {phase === 'connecting' && (<><Spinner /><Message color={C.text}>{state.message}</Message></>)}

        {phase === 'countdown' && (<>
          <Message color={C.text}>Chuẩn bị…</Message>
          <div style={{ fontSize: 160, fontWeight: 800, color: C.primary, lineHeight: 1 }}>{state.countdown}</div>
        </>)}

        {phase === 'walking' && (<>
          <Message color={C.text}><b>Hãy đi bộ thẳng như bình thường</b></Message>
          <Ring value={state.elapsed / WALK_SEC} label={`${WALK_SEC - state.elapsed}`} sub="giây nữa" />
          <Message>Máy sẽ tự dừng và báo khi xong.</Message>
        </>)}

        {phase === 'analyzing' && (<><Spinner /><Message color={C.text}>{state.message}</Message></>)}
      </div>
      {askCancel && (
        <ConfirmDialog text="Dừng lần đo này?" yes="Dừng đo" no="Tiếp tục đo"
          onYes={cancel} onNo={() => setAskCancel(false)} />
      )}
    </Screen>
  )
}

function Ring({ value, label, sub }) {
  const r = 110, c = 2 * Math.PI * r
  return (
    <div style={{ position: 'relative', width: 260, height: 260 }}>
      <svg width="260" height="260" viewBox="0 0 260 260" aria-hidden="true">
        <circle cx="130" cy="130" r={r} fill="none" stroke={C.soft} strokeWidth="20" />
        <circle cx="130" cy="130" r={r} fill="none" stroke={C.primary} strokeWidth="20" strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={c * (1 - Math.min(1, value))} transform="rotate(-90 130 130)"
          style={{ transition: 'stroke-dashoffset 0.3s linear' }} />
      </svg>
      <div style={{ ...center, position: 'absolute', inset: 0, gap: 0 }}>
        <div style={{ fontSize: 88, fontWeight: 800, lineHeight: 1 }}>{label}</div>
        <div style={{ fontSize: 22, color: C.muted }}>{sub}</div>
      </div>
    </div>
  )
}

function Spinner() {
  return (
    <>
      <style>{'@keyframes si-spin{to{transform:rotate(360deg)}}'}</style>
      <div style={{ width: 96, height: 96, borderRadius: 48, border: `10px solid ${C.soft}`,
        borderTopColor: C.primary, animation: 'si-spin 1s linear infinite' }} />
    </>
  )
}

const center = { flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 20 }
const bigIcon = {
  width: 120, height: 120, borderRadius: 60, border: '8px solid', fontSize: 72, fontWeight: 800,
  display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '24px auto 8px',
}
