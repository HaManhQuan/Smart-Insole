/**
 * Kết quả: 1 thẻ lớn (màu + biểu tượng + chữ), lời khuyên, đọc to kết quả.
 * Không hiển thị xác suất / số kỹ thuật.
 */
import { useEffect } from 'react'
import { Screen, BigButton, C, labelOf } from '../ui'
import { speak } from '../feedback'

const ADVICE = {
  Normal: [
    'Dáng đi chưa thấy dấu hiệu của bệnh Parkinson.',
    'Nên đo lại mỗi tháng một lần để theo dõi.',
  ],
  Uncertain: [
    'Kết quả lần này chưa đủ chắc chắn.',
    'Hãy đo lại trên đường bằng phẳng. Nếu vẫn ra kết quả này, nên đi khám bác sĩ chuyên khoa thần kinh.',
  ],
  Parkinson: [
    'Dáng đi có dấu hiệu thường gặp ở người bệnh Parkinson.',
    'Nên đi khám bác sĩ chuyên khoa thần kinh sớm để được kiểm tra.',
  ],
  'Insufficient data': [
    'Máy chưa thu đủ bước chân để phân tích.',
    'Hãy đo lại và đi liên tục cho đến khi máy báo xong.',
  ],
}

export default function ResultScreen({ profile, diagnosis, onAgain, onHome }) {
  const key = ADVICE[diagnosis?.diagnosis] ? diagnosis.diagnosis : 'Insufficient data'
  const L = labelOf(key)
  const [line1, line2] = ADVICE[key]

  useEffect(() => { speak(`Kết quả: ${L.title}. ${line2}`) }, [L.title, line2])

  return (
    <Screen
      title={`Kết quả của ${profile.full_name}`}
      footer={<>
        <BigButton onClick={onAgain}>Đo lại</BigButton>
        <BigButton kind="secondary" onClick={onHome}>Về trang đầu</BigButton>
      </>}
    >
      <div style={{ background: L.bg, border: `4px solid ${L.color}`, borderRadius: 20, padding: '24px 20px',
        textAlign: 'center' }}>
        <div style={{ width: 96, height: 96, borderRadius: 48, background: L.color, color: '#fff', fontSize: 60,
          fontWeight: 800, display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 12px' }}>
          {L.icon}
        </div>
        <div style={{ fontSize: 34, fontWeight: 800, color: L.color, lineHeight: 1.2 }}>{L.title}</div>
      </div>
      <p style={{ fontSize: 24, margin: 0 }}>{line1}</p>
      <p style={{ fontSize: 24, margin: 0, fontWeight: 700 }}>{line2}</p>
      <p style={{ fontSize: 18, color: C.muted, margin: '8px 0 0' }}>
        Kết quả chỉ dùng để sàng lọc, không thay thế chẩn đoán của bác sĩ.
      </p>
    </Screen>
  )
}
