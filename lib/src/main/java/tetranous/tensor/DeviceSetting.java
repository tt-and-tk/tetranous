package tetranous.tensor;

import java.util.Objects;

/// {@summary デバイスの設定を1つ持つ．}  
final class DeviceSetting {

    /// {@summary 設定されたデバイス．未設定なら`null`．}  
    private volatile Device device;

    /// {@summary デバイスを設定する．}  
    ///
    /// @param device 設定するデバイス  
    /// @throws NullPointerException `device`が`null`の場合  
    /// @throws IllegalStateException 既に別のデバイスが設定されている場合  
    synchronized void set(Device device) {
        Objects.requireNonNull(device, "device");

        // 未設定なら設定し，設定済みなら同じ値であることだけを確かめる
        if (this.device == null) {
            this.device = device;
        } else if (this.device != device) {
            throw new IllegalStateException(
                    "デバイスは既に" + this.device + "に設定されており，" + device + "に変えられない");
        }
    }

    /// {@summary 設定されたデバイスを返す．}  
    ///
    /// @return 設定されたデバイス  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    Device get() {
        Device current = this.device;

        // 設定されていなければ，例外を投げる
        if (current == null) {
            throw new IllegalStateException("デバイスが設定されていない．先にTensor.setDeviceを呼ぶ");
        }

        return current;
    }
}
