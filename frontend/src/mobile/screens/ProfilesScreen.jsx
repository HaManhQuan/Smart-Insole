/**
 * Màn hình đầu: "Ai sẽ đo hôm nay?" — mỗi người 1 nút lớn.
 */
import { Screen, BigButton, Message, C } from '../ui'

export default function ProfilesScreen({ profiles, familyName, oldCount, notice, onPick, onAdd, onMoveOld,
  onFamily, onSettings }) {
  return (
    <Screen
      title="Ai sẽ đo hôm nay?"
      footer={<>
        <BigButton kind="secondary" onClick={onFamily}>Nhóm: {familyName}</BigButton>
        <BigButton kind="plain" onClick={onSettings}>⚙ Cài đặt</BigButton>
      </>}
    >
      {notice && <Message color={C.text}>{notice}</Message>}
      {profiles.length === 0 && (
        <Message>Chưa có ai. Hãy thêm người cần đo.</Message>
      )}
      {profiles.map((p) => (
        <button key={p.id} onClick={() => onPick(p)} style={card}>
          <span style={avatar}>{p.full_name.trim().split(/\s+/).pop().charAt(0).toUpperCase()}</span>
          <span style={{ textAlign: 'left' }}>
            <span style={{ display: 'block', fontSize: 28, fontWeight: 800 }}>{p.full_name}</span>
            <span style={{ display: 'block', fontSize: 22, color: C.muted }}>
              {new Date().getFullYear() - p.birth_year} tuổi
            </span>
          </span>
        </button>
      ))}
      <BigButton kind="secondary" onClick={onAdd}>＋ Thêm người</BigButton>
      {oldCount > 0 && (
        <BigButton kind="secondary" onClick={onMoveOld}>Đưa {oldCount} hồ sơ cũ trên máy vào nhóm</BigButton>
      )}
    </Screen>
  )
}

const card = {
  display: 'flex', alignItems: 'center', gap: 16, width: '100%', minHeight: 96, padding: '12px 16px',
  background: C.soft, border: `3px solid ${C.line}`, borderRadius: 16, cursor: 'pointer', color: C.text,
  fontFamily: 'inherit', boxSizing: 'border-box',
}
const avatar = {
  width: 64, height: 64, borderRadius: 32, background: C.primary, color: '#fff', fontSize: 30, fontWeight: 800,
  display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
}
