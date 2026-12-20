package tetranous.tensor;

/**
 * {@summary テンソルの要素を置き，演算を行う場所(デバイス)．}
 *
 * <p>プログラム全体で1つだけ使う．設定の仕方は{@link Tensor#setDevice(Device)}を参照．
 */
public enum Device {

    /** CPUと主記憶． */
    CPU
}
