/**
 * Đăng nhập / tạo tài khoản. Chỉ làm 1 lần trên mỗi điện thoại.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, Field, errorText, C } from '../ui'
import { login, register } from '../account'

export default function AuthScreen({ onDone, onSettings }) {
  const [isNew, setIsNew] = useState(false)
  const [phone, setPhone] = useState('')
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const digits = phone.replace(/\D/g, '')
  const valid = digits.length >= 9 && digits.length <= 15 && password.length >= (isNew ? 6 : 1) && (!isNew || name.trim())

  async function submit(e) {
    e.preventDefault()
    if (!valid || busy) return
    setError(''); setBusy(true)
    try {
      if (isNew) await register(digits, name.trim(), password)
      else await login(digits, password)
      await onDone()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={submit}>
      <Screen
        title={isNew ? 'Tạo tài khoản' : 'Đăng nhập'}
        footer={<BigButton kind="plain" onClick={onSettings}>⚙ Địa chỉ máy chủ</BigButton>}
      >
        <p style={{ fontSize: 22, color: C.muted, margin: 0 }}>
          Dành cho người nhà. Ông bà được đo không cần tài khoản.
        </p>
        <Field label="Số điện thoại" value={phone} onChange={(e) => setPhone(e.target.value)} inputMode="tel"
          autoComplete="username" placeholder="Ví dụ: 0912345678" />
        {isNew && (
          <Field label="Tên của bạn" value={name} onChange={(e) => setName(e.target.value)} maxLength={60}
            placeholder="Ví dụ: Cô Lan" />
        )}
        <Field label={isNew ? 'Mật khẩu (ít nhất 6 ký tự)' : 'Mật khẩu'} type="password" value={password} maxLength={100}
          onChange={(e) => setPassword(e.target.value)} autoComplete={isNew ? 'new-password' : 'current-password'} />
        {error && <Message color={C.red}>{error}</Message>}
        <BigButton type="submit" disabled={!valid || busy}>
          {busy ? 'Đang xử lý…' : isNew ? 'Tạo tài khoản' : 'Đăng nhập'}
        </BigButton>
        <BigButton kind="secondary" onClick={() => { setIsNew(!isNew); setError('') }}>
          {isNew ? 'Tôi đã có tài khoản' : 'Tạo tài khoản mới'}
        </BigButton>
      </Screen>
    </form>
  )
}
