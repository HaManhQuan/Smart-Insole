import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import MobileApp from './mobile/MobileApp.jsx'
import { isNativeApp } from './services/bleServices'

// App điện thoại (Capacitor) → giao diện đơn giản cho người cao tuổi; trình duyệt → giao diện bác sĩ.
// Thử giao diện điện thoại trên trình duyệt: thêm ?mobile vào địa chỉ.
const useMobile = isNativeApp || new URLSearchParams(window.location.search).has('mobile')
const Root = useMobile ? MobileApp : App

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>
)
