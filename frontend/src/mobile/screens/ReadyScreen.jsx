/**
 * Chuẩn bị: hướng dẫn ngắn + 1 nút "Bắt đầu đo".
 */
import { Screen, BigButton, C } from '../ui'
import { WALK_SEC } from '../walkSession'

const STEPS = [
  'Mang lót giày vào chân phải và bật công tắc.',
  'Đi thử 10 mét để đo tốc độ (người nhà bấm giờ, có thể bỏ qua).',
  'Bỏ điện thoại vào túi hoặc để người nhà cầm, đi cạnh.',
  `Khi nghe “Bắt đầu đi bộ”, hãy đi thẳng như bình thường trong ${WALK_SEC} giây.`,
]

export default function ReadyScreen({ profile, onBack, onStart, onHistory, onEdit }) {
  return (
    <Screen
      title={profile.full_name}
      onBack={onBack}
      footer={
        <>
          <BigButton onClick={onStart} style={{ minHeight: 88, fontSize: 30 }}>▶ Bắt đầu đo</BigButton>
          <BigButton kind="secondary" onClick={onHistory}>Xem các lần đo trước</BigButton>
          <BigButton kind="plain" onClick={onEdit}>✎ Sửa hồ sơ, ghi chú</BigButton>
        </>
      }
    >
      {profile.notes && <p style={{ fontSize: 22, margin: 0 }}><b>Ghi chú:</b> {profile.notes}</p>}
      <h2 style={{ fontSize: 26, margin: '8px 0 0' }}>Cách đo</h2>
      <ol style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: 14 }}>
        {STEPS.map((t, i) => (
          <li key={i} style={{ display: 'flex', gap: 14, alignItems: 'flex-start' }}>
            <span style={num}>{i + 1}</span>
            <span style={{ fontSize: 24 }}>{t}</span>
          </li>
        ))}
      </ol>
      <p style={{ fontSize: 22, color: C.muted, margin: '8px 0 0' }}>
        Nên đi trên đường bằng phẳng, có người đi kèm để tránh ngã.
      </p>
    </Screen>
  )
}

const num = {
  width: 44, height: 44, borderRadius: 22, background: C.primary, color: '#fff', fontWeight: 800, fontSize: 24,
  display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
}
