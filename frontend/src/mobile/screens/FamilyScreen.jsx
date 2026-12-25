/**
 * Nhóm gia đình: mã mời, thành viên, đăng xuất. Chủ nhóm đổi được mã và xoá thành viên.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, ConfirmDialog, errorText, C, st } from '../ui'
import api from '../../services/apiService'

export default function FamilyScreen({ family, onChanged, onBack, onLogout }) {
  const [ask, setAsk] = useState(null)        // { text, yes, run }
  const [error, setError] = useState('')
  const owner = family.my_role === 'owner'

  async function confirm() {
    const { run } = ask
    setAsk(null); setError('')
    try {
      await run()
      await onChanged()
    } catch (err) {
      setError(errorText(err))
    }
  }

  return (
    <Screen title={family.name} onBack={onBack}>
      <section style={{ background: C.soft, borderRadius: 16, padding: 16, textAlign: 'center' }}>
        <span style={st.fieldLabel}>Mã mời người nhà</span>
        <div data-testid="invite-code" style={{ fontSize: 48, fontWeight: 800, letterSpacing: 6 }}>
          {family.invite_code.slice(0, 3)} {family.invite_code.slice(3)}
        </div>
        <p style={{ fontSize: 20, color: C.muted, margin: '4px 0 0' }}>
          Người nhà tạo tài khoản rồi nhập mã này. Chỉ đưa mã cho người trong nhà.
        </p>
        {owner && (
          <BigButton kind="plain" onClick={() => setAsk({ text: 'Đổi mã mời? Mã cũ sẽ không dùng được nữa.', yes: 'Đổi mã',
            run: () => api.families.newCode() })}>Đổi mã mới</BigButton>
        )}
      </section>
      {error && <Message color={C.red}>{error}</Message>}
      <section>
        <span style={st.fieldLabel}>Thành viên</span>
        {family.members.map((m) => (
          <div key={m.user_id} style={{ borderBottom: `2px solid ${C.line}`, padding: '10px 0' }}>
            <div style={{ fontSize: 24, fontWeight: 700 }}>
              {m.display_name}{m.is_me ? ' (bạn)' : ''}
            </div>
            <div style={{ fontSize: 20, color: C.muted }}>{m.phone}{m.role === 'owner' ? ' · Chủ nhóm' : ''}</div>
            {owner && !m.is_me && (
              <BigButton kind="danger" style={{ marginTop: 8, minHeight: 56, fontSize: 22 }}
                onClick={() => setAsk({ text: `Xoá ${m.display_name} khỏi nhóm? Người này sẽ không xem được kết quả nữa.`,
                  yes: 'Xoá', run: () => api.families.removeMember(m.user_id) })}>Xoá khỏi nhóm</BigButton>
            )}
          </div>
        ))}
      </section>
      <BigButton kind="secondary" onClick={onLogout}>Đăng xuất</BigButton>
      <BigButton kind="plain" onClick={() => setAsk({ text: `Rời nhóm ${family.name}?`, yes: 'Rời nhóm',
        run: () => api.families.removeMember(family.members.find((m) => m.is_me).user_id) })}>Rời nhóm</BigButton>
      {ask && <ConfirmDialog text={ask.text} yes={ask.yes} no="Không" onYes={confirm} onNo={() => setAsk(null)} />}
    </Screen>
  )
}
