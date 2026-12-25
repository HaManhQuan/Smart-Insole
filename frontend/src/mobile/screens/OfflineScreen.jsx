/**
 * Đã đăng nhập nhưng chưa liên lạc được máy chủ khi mở app.
 */
import { Screen, BigButton, Message, C } from '../ui'

export default function OfflineScreen({ message, onRetry, onSettings }) {
  return (
    <Screen title="Chưa kết nối được" footer={<BigButton kind="plain" onClick={onSettings}>⚙ Cài đặt</BigButton>}>
      <Message color={C.red}>{message}</Message>
      <BigButton onClick={onRetry}>Thử lại</BigButton>
    </Screen>
  )
}
