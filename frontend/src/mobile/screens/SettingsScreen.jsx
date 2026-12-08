/**
 * Cài đặt (thường do người nhà làm 1 lần): địa chỉ máy chủ, giọng nói, lót giày, xoá hồ sơ.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, ConfirmDialog, C, st } from '../ui'
import { getApiUrl, pingServer, saveServerUrl } from '../../services/apiService'
import bleService, { isNativeApp } from '../../services/bleServices'
import { removeProfile } from '../profiles'

export default function SettingsScreen({ profiles, voiceOn, onVoiceChange, onProfilesChanged, onBack, firstRun }) {
  const [url, setUrl] = useState(getApiUrl().replace(/\/api\/v1$/, ''))
  const [check, setCheck] = useState(null)          // {ok, text}
  const [busy, setBusy] = useState(false)
  const [toDelete, setToDelete] = useState(null)
  const [forgot, setForgot] = useState(false)

  async function testAndSave() {
    setBusy(true); setCheck(null)
    try {
      const h = await pingServer(url)
      await saveServerUrl(url)
      const model = h?.services?.ml_model?.status === 'ok'
      setCheck({ ok: true, text: model ? '✓ Đã kết nối máy chủ.' : '✓ Đã kết nối, nhưng máy chủ chưa nạp mô hình.' })
      if (firstRun) setTimeout(onBack, 800)
    } catch (err) {
      setCheck({ ok: false, text: '✗ Không kết nối được. Kiểm tra laptop và điện thoại dùng chung Wi-Fi, và địa chỉ đúng.' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <Screen title="Cài đặt" onBack={firstRun ? null : onBack}>
      <section>
        <label>
          <span style={st.fieldLabel}>Địa chỉ máy chủ</span>
          <input style={st.input} value={url} onChange={(e) => setUrl(e.target.value)} autoCapitalize="off"
            autoCorrect="off" inputMode="url" placeholder="Ví dụ: 192.168.1.10:8100" />
        </label>
        <BigButton onClick={testAndSave} disabled={busy || !url.trim()} style={{ marginTop: 12 }}>
          {busy ? 'Đang kiểm tra…' : 'Kiểm tra và lưu'}
        </BigButton>
        {check && <Message color={check.ok ? C.green : C.red}>{check.text}</Message>}
      </section>

      {!firstRun && (<>
        <section>
          <span style={st.fieldLabel}>Hướng dẫn bằng giọng nói</span>
          <div style={{ display: 'flex', gap: 12 }}>
            <BigButton kind={voiceOn ? 'primary' : 'secondary'} onClick={() => onVoiceChange(true)} style={{ flex: 1 }}>
              {voiceOn ? '✓ ' : ''}Bật
            </BigButton>
            <BigButton kind={!voiceOn ? 'primary' : 'secondary'} onClick={() => onVoiceChange(false)} style={{ flex: 1 }}>
              {!voiceOn ? '✓ ' : ''}Tắt
            </BigButton>
          </div>
        </section>

        {isNativeApp && (
          <section>
            <span style={st.fieldLabel}>Lót giày</span>
            <BigButton kind="secondary" onClick={async () => { await bleService.forgetDevice(); setForgot(true) }}>
              Ghép lót giày khác
            </BigButton>
            {forgot && <Message color={C.green}>Lần đo tới sẽ hỏi chọn lót giày.</Message>}
          </section>
        )}

        {profiles.length > 0 && (
          <section>
            <span style={st.fieldLabel}>Xoá người khỏi điện thoại</span>
            {profiles.map((p) => (
              <BigButton key={p.id} kind="danger" onClick={() => setToDelete(p)} style={{ marginBottom: 10 }}>
                Xoá {p.full_name}
              </BigButton>
            ))}
          </section>
        )}
      </>)}

      {toDelete && (
        <ConfirmDialog text={`Xoá ${toDelete.full_name} khỏi điện thoại? Kết quả cũ vẫn được giữ trên máy chủ.`}
          yes="Xoá" no="Không xoá"
          onYes={async () => { await removeProfile(toDelete.id); setToDelete(null); onProfilesChanged() }}
          onNo={() => setToDelete(null)} />
      )}
    </Screen>
  )
}
