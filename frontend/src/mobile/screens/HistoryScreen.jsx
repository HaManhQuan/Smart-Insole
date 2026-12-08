/**
 * Các lần đo trước của 1 người: ngày giờ + kết quả (màu + chữ).
 */
import { useEffect, useState } from 'react'
import { Screen, Message, C, labelOf } from '../ui'
import api from '../../services/apiService'

export default function HistoryScreen({ profile, onBack }) {
  const [items, setItems] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    api.patients.sessions(profile.id, 30)
      .then((list) => setItems((list.items ?? list).filter((s) => s.diagnosis)))
      .catch((err) => setError(`Không tải được: ${err.message}`))
  }, [profile.id])

  return (
    <Screen title="Các lần đo trước" onBack={onBack}>
      {error && <Message color={C.red}>{error}</Message>}
      {!items && !error && <Message>Đang tải…</Message>}
      {items?.length === 0 && <Message>Chưa có lần đo nào.</Message>}
      {items?.map((s) => {
        const L = labelOf(s.diagnosis)
        const d = new Date(s.started_at.endsWith('Z') ? s.started_at : `${s.started_at}Z`)
        return (
          <div key={s.id} style={{ display: 'flex', alignItems: 'center', gap: 14, padding: '14px 16px',
            border: `3px solid ${L.color}`, background: L.bg, borderRadius: 14 }}>
            <span style={{ width: 48, height: 48, borderRadius: 24, background: L.color, color: '#fff',
              fontSize: 28, fontWeight: 800, display: 'flex', alignItems: 'center', justifyContent: 'center',
              flexShrink: 0 }}>{L.icon}</span>
            <span>
              <span style={{ display: 'block', fontSize: 24, fontWeight: 800, color: L.color }}>{L.title}</span>
              <span style={{ display: 'block', fontSize: 20, color: C.muted }}>
                {d.toLocaleDateString('vi-VN')} lúc {d.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' })}
              </span>
            </span>
          </div>
        )
      })}
    </Screen>
  )
}
