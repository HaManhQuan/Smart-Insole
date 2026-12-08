/**
 * Thêm người đo: tên, năm sinh, giới tính (2 nút lớn). Làm 1 lần.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, C, st } from '../ui'
import { addProfile } from '../profiles'

export default function AddProfileScreen({ onBack, onSaved }) {
  const [name, setName] = useState('')
  const [year, setYear] = useState('')
  const [gender, setGender] = useState(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)

  const thisYear = new Date().getFullYear()
  const y = Number(year)
  const valid = name.trim().length >= 2 && y >= 1900 && y <= thisYear && gender

  async function save() {
    setError(''); setSaving(true)
    try {
      onSaved(await addProfile({ full_name: name.trim(), birth_year: y, gender }))
    } catch (err) {
      setError(`Không lưu được: ${err.message}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Screen
      title="Thêm người đo"
      onBack={onBack}
      footer={<BigButton onClick={save} disabled={!valid || saving}>{saving ? 'Đang lưu…' : 'Lưu'}</BigButton>}
    >
      <label>
        <span style={st.fieldLabel}>Họ và tên</span>
        <input style={st.input} value={name} onChange={(e) => setName(e.target.value)}
          placeholder="Ví dụ: Nguyễn Văn An" autoComplete="off" />
      </label>
      <label>
        <span style={st.fieldLabel}>Năm sinh</span>
        <input style={st.input} value={year} inputMode="numeric" maxLength={4}
          onChange={(e) => setYear(e.target.value.replace(/\D/g, ''))} placeholder="Ví dụ: 1955" />
      </label>
      <div>
        <span style={st.fieldLabel}>Giới tính</span>
        <div style={{ display: 'flex', gap: 12 }}>
          {[['male', 'Nam'], ['female', 'Nữ']].map(([v, t]) => (
            <BigButton key={v} kind={gender === v ? 'primary' : 'secondary'} onClick={() => setGender(v)}
              style={{ flex: 1 }}>
              {gender === v ? '✓ ' : ''}{t}
            </BigButton>
          ))}
        </div>
      </div>
      {error && <Message color={C.red}>{error}</Message>}
    </Screen>
  )
}
