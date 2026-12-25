/**
 * Thêm hoặc sửa người được đo: tên, năm sinh, giới tính (2 nút lớn), ghi chú.
 * Chủ nhóm xoá được hồ sơ (xoá hẳn cả các lần đo).
 */
import { useState } from 'react'
import { Screen, BigButton, Message, ConfirmDialog, Field, errorText, C, st } from '../ui'
import api from '../../services/apiService'
import { saveProfile } from '../profiles'

export default function ProfileFormScreen({ profile, canDelete, onBack, onSaved, onDeleted }) {
  const [name, setName] = useState(profile?.full_name ?? '')
  const [year, setYear] = useState(profile ? String(profile.birth_year) : '')
  const [gender, setGender] = useState(profile?.gender ?? null)
  const [notes, setNotes] = useState(profile?.notes ?? '')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [askDelete, setAskDelete] = useState(false)

  const y = Number(year)
  const valid = name.trim().length >= 2 && y >= 1900 && y <= new Date().getFullYear() && gender

  async function run(call, done) {
    setError(''); setBusy(true)
    try {
      await done(await call())
    } catch (err) {
      setError(`Chưa làm được. ${errorText(err)}`)
      setBusy(false)
    }
  }
  const save = () => run(() => saveProfile(profile?.id,
    { full_name: name.trim(), birth_year: y, gender, notes: notes.trim() || null }), onSaved)

  return (
    <Screen
      title={profile ? 'Sửa hồ sơ' : 'Thêm người đo'}
      onBack={onBack}
      footer={<BigButton onClick={save} disabled={!valid || busy}>{busy ? 'Đang lưu…' : 'Lưu'}</BigButton>}
    >
      <Field label="Họ và tên" value={name} onChange={(e) => setName(e.target.value)} maxLength={120}
        placeholder="Ví dụ: Nguyễn Văn An" />
      <Field label="Năm sinh" value={year} inputMode="numeric" maxLength={4} placeholder="Ví dụ: 1955"
        onChange={(e) => setYear(e.target.value.replace(/\D/g, ''))} />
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
      <label>
        <span style={st.fieldLabel}>Ghi chú (không bắt buộc)</span>
        <textarea style={{ ...st.input, minHeight: 110, fontFamily: 'inherit' }} value={notes} maxLength={500}
          onChange={(e) => setNotes(e.target.value)} placeholder="Ví dụ: thuốc đang uống, bệnh nền" />
      </label>
      {error && <Message color={C.red}>{error}</Message>}
      {profile && canDelete && (
        <BigButton kind="danger" disabled={busy} onClick={() => setAskDelete(true)}>Xoá hồ sơ</BigButton>
      )}
      {askDelete && (
        <ConfirmDialog text={`Xoá hẳn hồ sơ ${profile.full_name} và mọi lần đo? Không khôi phục lại được.`}
          yes="Xoá hẳn" no="Không xoá" onNo={() => setAskDelete(false)}
          onYes={() => { setAskDelete(false); run(() => api.families.deletePatient(profile.id), onDeleted) }} />
      )}
    </Screen>
  )
}
