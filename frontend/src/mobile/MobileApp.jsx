/**
 * MobileApp.jsx — Giao diện app điện thoại cho người cao tuổi / người nhà.
 * ==========================================================================
 *   Chọn người → Chuẩn bị → Đi 10 mét (bỏ qua được) → Đi bộ 60 giây (tự dừng) → Kết quả
 * Dùng chung với bản web: bleServices (BLE), apiService (REST + WebSocket), backend.
 *
 * Chạy trên trình duyệt để thử: http://localhost:5180/?mobile
 *   thêm &mock → giả lập lót giày (không cần phần cứng).
 */
import { useCallback, useEffect, useState } from 'react'
import { Preferences } from '@capacitor/preferences'
import { loadServerUrl } from '../services/apiService'
import { isNativeApp } from '../services/bleServices'
import { setVoiceEnabled } from './feedback'
import { loadProfiles } from './profiles'
import ProfilesScreen from './screens/ProfilesScreen'
import AddProfileScreen from './screens/AddProfileScreen'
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
  const [profiles, setProfiles] = useState([])
  const [voiceOn, setVoiceOn] = useState(true)
  // { name, profile?, diagnosis?, walkKey?, walkSpeed? }
  const [page, setPage] = useState({ name: 'profiles' })

  const reloadProfiles = useCallback(async () => setProfiles(await loadProfiles()), [])

  useEffect(() => {
    (async () => {
      const saved = await loadServerUrl()
      const { value } = await Preferences.get({ key: VOICE_KEY })
      const on = value !== 'false'
      setVoiceOn(on); setVoiceEnabled(on)
      await reloadProfiles()
      if (isNativeApp && !saved) setPage({ name: 'settings', firstRun: true })   // lần đầu: nhập địa chỉ máy chủ
      setReady(true)
    })()
  }, [reloadProfiles])

  const go = (name, extra = {}) => setPage((p) => ({ ...p, ...extra, name, firstRun: false }))
  const home = () => setPage({ name: 'profiles' })
  const startWalk = (extra = {}) => go('walk', { ...extra, walkKey: Date.now() })
  const startSpeed = () => go('speed', { walkSpeed: null })
  const onDone = useCallback((diagnosis) => setPage((p) => ({ ...p, name: 'result', diagnosis })), [])

  async function changeVoice(on) {
    setVoiceOn(on); setVoiceEnabled(on)
    await Preferences.set({ key: VOICE_KEY, value: String(on) })
  }

  if (!ready) return null
  const { profile } = page

  switch (page.name) {
    case 'add':
      return <AddProfileScreen onBack={home}
        onSaved={async (p) => { await reloadProfiles(); go('ready', { profile: p }) }} />
    case 'ready':
      return <ReadyScreen profile={profile} onBack={home} onStart={startSpeed} onHistory={() => go('history')} />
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
      return <SettingsScreen profiles={profiles} voiceOn={voiceOn} onVoiceChange={changeVoice}
        onProfilesChanged={reloadProfiles} onBack={home} firstRun={page.firstRun} />
    default:
      return <ProfilesScreen profiles={profiles} onPick={(p) => go('ready', { profile: p })}
        onAdd={() => go('add')} onSettings={() => go('settings')} />
  }
}
