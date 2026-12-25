/**
 * MobileApp.jsx — Giao diện app điện thoại cho người cao tuổi / người nhà.
 * ==========================================================================
 *   (lần đầu) Đăng nhập → Vào nhóm gia đình
 *   Chọn người → Chuẩn bị → Đi 10 mét (bỏ qua được) → Đi bộ 60 giây (tự dừng) → Kết quả
 * Người nhà đo hộ và người thân ở xa cùng một nhóm: ai cũng xem lịch sử và sửa được hồ sơ.
 * Dùng chung với bản web: bleServices (BLE), apiService (REST + WebSocket), backend.
 *
 * Chạy trên trình duyệt để thử: http://localhost:5180/?mobile
 *   thêm &mock → giả lập lót giày (không cần phần cứng).
 */
import { useCallback, useEffect, useState } from 'react'
import { Preferences } from '@capacitor/preferences'
import api, { loadServerUrl } from '../services/apiService'
import { isNativeApp } from '../services/bleServices'
import { forgetToken, logout, restoreToken } from './account'
import { setVoiceEnabled } from './feedback'
import { loadOldProfiles, loadProfiles, moveOldProfiles } from './profiles'
import { errorText } from './ui'
import AuthScreen from './screens/AuthScreen'
import JoinFamilyScreen from './screens/JoinFamilyScreen'
import FamilyScreen from './screens/FamilyScreen'
import OfflineScreen from './screens/OfflineScreen'
import ProfilesScreen from './screens/ProfilesScreen'
import ProfileFormScreen from './screens/ProfileFormScreen'
import ReadyScreen from './screens/ReadyScreen'
import SpeedScreen from './screens/SpeedScreen'
import WalkScreen from './screens/WalkScreen'
import ResultScreen from './screens/ResultScreen'
import HistoryScreen from './screens/HistoryScreen'
import SettingsScreen from './screens/SettingsScreen'

const VOICE_KEY = 'voiceOn'
const MOCK = !isNativeApp && new URLSearchParams(window.location.search).has('mock')

export default function MobileApp() {
  const [ready, setReady] = useState(false)
  const [family, setFamily] = useState(null)
  const [profiles, setProfiles] = useState([])
  const [oldCount, setOldCount] = useState(0)       // hồ sơ của bản app cũ còn trên máy
  const [notice, setNotice] = useState('')
  const [voiceOn, setVoiceOn] = useState(true)
  // { name, profile?, diagnosis?, walkKey?, walkSpeed?, message? }
  const [page, setPage] = useState({ name: 'profiles' })

  /**
   * Tải lại tài khoản, nhóm, hồ sơ rồi mở màn hình target.
   * target = null: chỉ cập nhật dữ liệu, không chuyển màn hình (người dùng có thể đã bấm sang chỗ khác).
   */
  const refresh = useCallback(async (target = 'profiles') => {
    try {
      const me = await api.auth.me()
      setFamily(me.family)
      if (!me.family) { setProfiles([]); setPage({ name: 'join' }); return }
      setProfiles(await loadProfiles())
      setOldCount((await loadOldProfiles()).length)
      if (target) setPage({ name: target })
    } catch (err) {
      if (err.status === 401) { await forgetToken(); setFamily(null); setPage({ name: 'auth' }) }
      else if (target) setPage({ name: 'offline', message: errorText(err) })
      else setNotice(errorText(err))
    }
  }, [])

  const enter = useCallback(async () => {
    if (await restoreToken()) await refresh()
    else setPage({ name: 'auth' })
  }, [refresh])

  useEffect(() => {
    (async () => {
      const saved = await loadServerUrl()
      const { value } = await Preferences.get({ key: VOICE_KEY })
      const on = value !== 'false'
      setVoiceOn(on); setVoiceEnabled(on)
      if (isNativeApp && !saved) setPage({ name: 'settings', firstRun: true })   // lần đầu: nhập địa chỉ máy chủ
      else await enter()
      setReady(true)
    })()
  }, [enter])

  const go = (name, extra = {}) => setPage((p) => ({ ...p, ...extra, name, firstRun: false }))
  const home = () => { setNotice(''); setPage({ name: 'profiles' }); refresh(null) }   // người nhà ở nơi khác có thể vừa sửa
  const startWalk = (extra = {}) => go('walk', { ...extra, walkKey: Date.now() })
  const startSpeed = () => go('speed', { walkSpeed: null })
  const onDone = useCallback((diagnosis) => setPage((p) => ({ ...p, name: 'result', diagnosis })), [])

  async function changeVoice(on) {
    setVoiceOn(on); setVoiceEnabled(on)
    await Preferences.set({ key: VOICE_KEY, value: String(on) })
  }

  async function signOut() {
    await logout()
    setFamily(null); setProfiles([]); setPage({ name: 'auth' })
  }

  async function moveOld() {
    try {
      const { moved, missing } = await moveOldProfiles()
      await refresh()
      setNotice(`Đã đưa ${moved} hồ sơ vào nhóm.${missing ? ` ${missing} hồ sơ không có trên máy chủ này.` : ''}`)
    } catch (err) {
      setNotice(errorText(err))
    }
  }

  if (!ready) return null
  const { profile } = page

  switch (page.name) {
    case 'auth':
      return <AuthScreen onDone={() => refresh()} onSettings={() => go('settings')} />
    case 'join':
      return <JoinFamilyScreen onDone={() => refresh()} onLogout={signOut} />
    case 'offline':
      return <OfflineScreen message={page.message} onRetry={enter} onSettings={() => go('settings')} />
    case 'family':
      return <FamilyScreen family={family} onChanged={() => refresh('family')} onBack={home} onLogout={signOut} />
    case 'add':
      return <ProfileFormScreen onBack={home} onSaved={(p) => go('ready', { profile: p })} />
    case 'edit':
      return <ProfileFormScreen profile={profile} canDelete={family?.my_role === 'owner'} onBack={() => go('ready')}
        onSaved={(p) => go('ready', { profile: p })} onDeleted={home} />
    case 'ready':
      return <ReadyScreen profile={profile} onBack={home} onStart={startSpeed} onHistory={() => go('history')}
        onEdit={() => go('edit')} />
    case 'speed':
      return <SpeedScreen profile={profile} onBack={() => go('ready')}
        onDone={(walkSpeed) => startWalk({ walkSpeed })} />
    case 'walk':
      return <WalkScreen key={page.walkKey} profile={profile} walkSpeed={page.walkSpeed} mock={MOCK} onDone={onDone}
        onExit={(why) => (why === 'retry' ? startWalk() : go('ready'))} />
    case 'result':
      return <ResultScreen profile={profile} diagnosis={page.diagnosis} onAgain={startSpeed} onHome={home} />
    case 'history':
      return <HistoryScreen profile={profile} onBack={() => go('ready')} />
    case 'settings':
      return <SettingsScreen voiceOn={voiceOn} onVoiceChange={changeVoice} onServerChanged={forgetToken}
        onBack={enter} firstRun={page.firstRun} />
    default:
      return <ProfilesScreen profiles={profiles} familyName={family?.name} oldCount={oldCount} notice={notice}
        onPick={(p) => { setNotice(''); go('ready', { profile: p }) }} onAdd={() => go('add')} onMoveOld={moveOld}
        onFamily={() => go('family')} onSettings={() => go('settings')} />
  }
}
