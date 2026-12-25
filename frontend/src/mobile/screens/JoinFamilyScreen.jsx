/**
 * Sau khi đăng nhập lần đầu: vào nhóm gia đình bằng mã mời, hoặc tạo nhóm mới.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, Field, errorText, C } from '../ui'
import api from '../../services/apiService'

export default function JoinFamilyScreen({ onDone, onLogout }) {
  const [code, setCode] = useState('')
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function run(call) {
    setError(''); setBusy(true)
    try {
      await call()
      await onDone()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Screen title="Nhóm gia đình" footer={<BigButton kind="plain" onClick={onLogout}>Đăng xuất</BigButton>}>
      <p style={{ fontSize: 22, color: C.muted, margin: 0 }}>
        Mọi người trong nhóm cùng xem được kết quả đo, dù ở xa.
      </p>
      {error && <Message color={C.red}>{error}</Message>}
      <section style={box}>
        <Field label="Có mã mời của người nhà" value={code} inputMode="numeric" maxLength={6} placeholder="6 chữ số"
          onChange={(e) => setCode(e.target.value.replace(/\D/g, ''))} />
        <BigButton disabled={busy || code.length !== 6} onClick={() => run(() => api.families.join(code))}
          style={{ marginTop: 12 }}>Vào nhóm</BigButton>
      </section>
      <section style={box}>
        <Field label="Chưa có nhóm" value={name} maxLength={60} placeholder="Ví dụ: Gia đình Hà"
          onChange={(e) => setName(e.target.value)} />
        <BigButton kind="secondary" disabled={busy || !name.trim()} onClick={() => run(() => api.families.create(name.trim()))}
          style={{ marginTop: 12 }}>Tạo nhóm mới</BigButton>
      </section>
    </Screen>
  )
}

const box = { border: `3px solid ${C.line}`, borderRadius: 16, padding: 16 }
