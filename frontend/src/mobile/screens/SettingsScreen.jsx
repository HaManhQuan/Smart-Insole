/**
 * Cài đặt (thường do người nhà làm 1 lần): địa chỉ máy chủ, giọng nói, lót giày.
 */
import { useState } from 'react'
import { Screen, BigButton, Message, C, st } from '../ui'
import { getApiUrl, pingServer, saveServerUrl } from '../../services/apiService'
import bleService, { isNativeApp } from '../../services/bleServices'

export default function SettingsScreen({ voiceOn, onVoiceChange, onServerChanged, onBack, firstRun }) {
  const [url, setUrl] = useState(getApiUrl().replace(/\/api\/v1$/, ''))
  const [check, setCheck] = useState(null)          // {ok, text}
  const [busy, setBusy] = useState(false)
  const [forgot, setForgot] = useState(false)

  async function testAndSave() {
    setBusy(true); setCheck(null)
    try {
      const h = await pingServer(url)
      const before = getApiUrl()
      if (await saveServerUrl(url) !== before) await onServerChanged()   // token của máy chủ cũ: không gửi sang máy chủ mới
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
      </>)}
    </Screen>
  )
}
