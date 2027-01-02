package tetranous.apps.mnist;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.URI;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.stream.Stream;
import java.util.zip.GZIPOutputStream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [MnistDataset]のテスト．}  
///
/// 外部とは通信せず，このクラスが動かすHTTPサーバーを配布元として使う．  
class MnistDatasetTest {

    /// {@summary 画像のファイル名．}  
    private static final String IMAGE_FILE = "images.gz";

    /// {@summary 正解の数字のファイル名．}  
    private static final String LABEL_FILE = "labels.gz";

    /// {@summary 1枚の画像の画素の数．}  
    private static final int PIXEL_COUNT = 784;

    /// {@summary ファイルを保存するディレクトリ．テストの始めには無い．}  
    private Path directory;

    /// {@summary 配布元として使うHTTPサーバー．}  
    private HttpServer server;

    /// {@summary 配布元のURI．試す順に並べる．}  
    private List<URI> sources;

    /// {@summary HTTPサーバーが返す応答．要求のパスをキーとする．キーに無いパスには404を返す．}  
    private final Map<String, Response> responses = new ConcurrentHashMap<>();

    /// {@summary HTTPサーバーが受け取った要求のパス．受け取った順に並べる．}  
    private final List<String> requests = new CopyOnWriteArrayList<>();

    /// {@summary HTTPサーバーが返す状態コード200の応答．}  
    ///
    /// @param body 送る本文  
    /// @param contentLength 応答のヘッダーで伝える本文の長さ．`body`より長ければ本文は途中で切れる  
    private record Response(byte[] body, int contentLength) {}

    /// {@summary このクラスのテストの前にデバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 各テストの前に2つの配布元を兼ねるHTTPサーバーを空いたポートで動かす．}  
    ///
    /// @param temporaryDirectory 保存先のディレクトリを置く一時ディレクトリ  
    /// @throws IOException HTTPサーバーを動かせない場合  
    /// @throws URISyntaxException HTTPサーバーのアドレスからURIを作れない場合  
    @BeforeEach
    void startServer(@TempDir Path temporaryDirectory) throws IOException, URISyntaxException {
        this.directory = temporaryDirectory.resolve("cache").resolve("mnist");
        this.server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        this.server.createContext("/", this::respond);
        this.server.start();

        // パスの違いで2つの配布元を区別する
        InetSocketAddress address = this.server.getAddress();
        URI root = MnistDatasetTest.rootUri(address.getAddress(), address.getPort());
        this.sources = List.of(root.resolve("/first/"), root.resolve("/second/"));
    }

    /// {@summary 各テストの後にHTTPサーバーを止める．}  
    @AfterEach
    void stopServer() {
        this.server.stop(0);
    }

    /// {@summary 画素は255で割った値になり，正解の数字はone-hotベクトルになる．行と画素の順はファイルの順と同じである．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void convertsPixelsAndLabels() throws IOException, InterruptedException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        this.save(MnistDatasetTest.LABEL_FILE, MnistDatasetTest.labelFile(9, 0));
        MnistDataset dataset = this.load();

        // 画素はimageFileで作った画素を255で割った値になり，順も変わらない
        Assertions.assertArrayEquals(new int[] {2, MnistDatasetTest.PIXEL_COUNT}, dataset.inputs().shape());
        for (int i = 0; i < MnistDatasetTest.PIXEL_COUNT; i++) {
            Assertions.assertEquals(i % 256 / 255f, dataset.inputs().get(0, i));
            Assertions.assertEquals((255 - i % 256) / 255f, dataset.inputs().get(1, i));
        }

        // 正解の数字は1枚目が9，2枚目が0である
        Assertions.assertArrayEquals(new int[] {2, 10}, dataset.targets().shape());
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                dataset.targets().toArray());
    }

    /// {@summary 必要なファイルがすべてあれば配布元に要求を送らない．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void usesSavedFilesWithoutRequest() throws IOException, InterruptedException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        this.save(MnistDatasetTest.LABEL_FILE, MnistDatasetTest.labelFile(9, 0));
        this.load();
        Assertions.assertEquals(List.of(), this.requests);
    }

    /// {@summary 保存先のディレクトリが無ければ作り，取得したファイルを配布元と同じ内容で保存する．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void savesDownloadedFilesInNewDirectory() throws IOException, InterruptedException {
        this.serve("/first/images.gz", MnistDatasetTest.imageFile());
        this.serve("/first/labels.gz", MnistDatasetTest.labelFile(9, 0));
        this.load();
        Assertions.assertEquals(List.of("/first/images.gz", "/first/labels.gz"), this.requests);
        this.assertSavedFiles();
    }

    /// {@summary 一部のファイルだけが無ければ，無いファイルだけを取得する．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void downloadsOnlyMissingFile() throws IOException, InterruptedException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        this.serve("/first/labels.gz", MnistDatasetTest.labelFile(9, 0));
        this.load();
        Assertions.assertEquals(List.of("/first/labels.gz"), this.requests);
        this.assertSavedFiles();
    }

    /// {@summary 1つ目の配布元が404を返せば2つ目の配布元から取得する．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void usesNextSourceAfterNotFound() throws IOException, InterruptedException {
        this.serve("/second/images.gz", MnistDatasetTest.imageFile());
        this.serve("/second/labels.gz", MnistDatasetTest.labelFile(9, 0));
        this.load();
        Assertions.assertEquals(
                List.of("/first/images.gz", "/second/images.gz", "/first/labels.gz", "/second/labels.gz"),
                this.requests);
        this.assertSavedFiles();
    }

    /// {@summary 応答の本文が途中で切れれば，その内容を残さず次の配布元から取得する．}  
    ///
    /// @throws IOException ファイルを読み書きできない場合，ファイルを取得できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    @Test
    void usesNextSourceAfterTruncatedResponse() throws IOException, InterruptedException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        byte[] labelFile = MnistDatasetTest.labelFile(9, 0);
        this.serve("/second/labels.gz", labelFile);

        // 途中までの内容を正しいファイルより長くし，後ろに残っていれば内容の違いとして分かるようにする
        byte[] partialBody = new byte[labelFile.length * 2];
        this.responses.put("/first/labels.gz", new Response(partialBody, partialBody.length + 1));

        this.load();
        Assertions.assertEquals(List.of("/first/labels.gz", "/second/labels.gz"), this.requests);
        this.assertSavedFiles();
    }

    /// {@summary すべての配布元から取得できなければ，配布元ごとの原因を付けた[IOException]を投げる．ファイルは残さない．}  
    ///
    /// @throws IOException 保存先のディレクトリを読めない場合  
    @Test
    void throwsWhenAllSourcesFail() throws IOException {
        // 1つ目の配布元は本文が途中で切れ，2つ目の配布元は404を返す
        this.responses.put("/first/images.gz", new Response(new byte[10], 20));
        IOException exception = Assertions.assertThrows(IOException.class, this::load);
        Assertions.assertEquals(2, exception.getSuppressed().length);
        Assertions.assertEquals(List.of("/first/images.gz", "/second/images.gz"), this.requests);
        Assertions.assertEquals(List.of(), this.savedFileNames());
    }

    /// {@summary 割り込まれれば[InterruptedException]を投げる．次の配布元は試さず，ファイルも残さない．}  
    ///
    /// @throws IOException 応答しない配布元を用意できない場合，保存先のディレクトリを読めない場合  
    /// @throws URISyntaxException 応答しない配布元のアドレスからURIを作れない場合  
    @Test
    void stopsWhenInterrupted() throws IOException, URISyntaxException {
        // 割り込みが検出される前に応答が届いて処理が進むことを防ぐため，1つ目の配布元は接続だけを受け付けて応答しない
        try (ServerSocket silentServer = new ServerSocket(0, 0, InetAddress.getLoopbackAddress())) {
            URI silentSource = MnistDatasetTest.rootUri(silentServer.getInetAddress(), silentServer.getLocalPort());
            this.sources = List.of(silentSource, this.sources.get(1));
            Thread.currentThread().interrupt();
            Assertions.assertThrows(InterruptedException.class, this::load);
        } finally {
            // ほかのテストに影響しないように割り込みの状態を戻す
            Thread.interrupted();
        }

        Assertions.assertEquals(List.of(), this.requests);
        Assertions.assertEquals(List.of(), this.savedFileNames());
    }

    /// {@summary 正解の数字が画像より少なければ[IllegalArgumentException]を投げる．}  
    ///
    /// @throws IOException ファイルを書き込めない場合  
    @Test
    void throwsWhenLabelsAreFewerThanImages() throws IOException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        this.save(MnistDatasetTest.LABEL_FILE, MnistDatasetTest.labelFile(9));
        Assertions.assertThrows(IllegalArgumentException.class, this::load);
    }

    /// {@summary 正解の数字が画像より多ければ[IllegalArgumentException]を投げる．}  
    ///
    /// @throws IOException ファイルを書き込めない場合  
    @Test
    void throwsWhenLabelsAreMoreThanImages() throws IOException {
        this.save(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.imageFile());
        this.save(MnistDatasetTest.LABEL_FILE, MnistDatasetTest.labelFile(9, 0, 1));
        Assertions.assertThrows(IllegalArgumentException.class, this::load);
    }

    /// {@summary データは指定した順に並び，割り切れない場合の最後のミニバッチは残りの件数になる．}  
    @Test
    void splitsInOrderWithRemainder() {
        List<MnistDataset> batches = MnistDatasetTest.numberedDataset(5).split(new int[] {3, 0, 4, 2, 1}, 2);
        Assertions.assertEquals(3, batches.size());
        MnistDatasetTest.assertRows(batches.get(0), 3, 0);
        MnistDatasetTest.assertRows(batches.get(1), 4, 2);
        MnistDatasetTest.assertRows(batches.get(2), 1);
    }

    /// {@summary 件数がバッチサイズで割り切れれば，すべてのミニバッチが同じ件数になる．}  
    @Test
    void splitsEvenly() {
        List<MnistDataset> batches = MnistDatasetTest.numberedDataset(4).split(new int[] {2, 3, 1, 0}, 2);
        Assertions.assertEquals(2, batches.size());
        MnistDatasetTest.assertRows(batches.get(0), 2, 3);
        MnistDatasetTest.assertRows(batches.get(1), 1, 0);
    }

    /// {@summary バッチサイズが件数以上なら，すべてのデータが1つのミニバッチに入る．}  
    @Test
    void splitsIntoSingleBatch() {
        for (int batchSize : new int[] {3, 4}) {
            List<MnistDataset> batches = MnistDatasetTest.numberedDataset(3).split(new int[] {1, 2, 0}, batchSize);
            Assertions.assertEquals(1, batches.size());
            MnistDatasetTest.assertRows(batches.get(0), 1, 2, 0);
        }
    }

    /// {@summary バッチサイズが1なら1件ずつに分け，1未満なら[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsBatchSizeLessThanOne() {
        MnistDataset dataset = MnistDatasetTest.numberedDataset(2);
        List<MnistDataset> batches = dataset.split(new int[] {1, 0}, 1);
        Assertions.assertEquals(2, batches.size());
        MnistDatasetTest.assertRows(batches.get(0), 1);
        MnistDatasetTest.assertRows(batches.get(1), 0);

        // 1未満のうち最も大きい0と，負の値を渡す
        for (int batchSize : new int[] {0, -1}) {
            Assertions.assertThrows(
                    IllegalArgumentException.class, () -> dataset.split(new int[] {1, 0}, batchSize));
        }
    }

    /// {@summary 並べる順の長さが件数より1つでも短いか長ければ，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsOrderOfDifferentLength() {
        MnistDataset dataset = MnistDatasetTest.numberedDataset(2);
        for (int[] order : new int[][] {{0}, {0, 1, 0}}) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> dataset.split(order, 1));
        }
    }

    /// {@summary 並べる順に0未満か件数以上の番号があれば，[IndexOutOfBoundsException]を投げる．}  
    @Test
    void rejectsRowOutOfRange() {
        MnistDataset dataset = MnistDatasetTest.numberedDataset(2);
        for (int row : new int[] {-1, 2}) {
            Assertions.assertThrows(
                    IndexOutOfBoundsException.class, () -> dataset.split(new int[] {0, row}, 2));
        }
    }

    /// {@summary 行の番号から値が決まるデータを作る．}  
    ///
    /// 画素は行と列の位置ごとに違う整数で，正解の数字は行の番号である．  
    ///
    /// @param dataCount 件数(0以上10以下)  
    /// @return 作ったデータ  
    private static MnistDataset numberedDataset(int dataCount) {
        // 画素には先頭からの位置を入れる
        float[] inputs = new float[dataCount * MnistDatasetTest.PIXEL_COUNT];
        for (int i = 0; i < inputs.length; i++) {
            inputs[i] = i;
        }

        // 行の番号を添字とする要素だけを1にする
        float[] targets = new float[dataCount * 10];
        for (int i = 0; i < dataCount; i++) {
            targets[i * 10 + i] = 1;
        }

        return new MnistDataset(
                Tensor.of(new int[] {dataCount, MnistDatasetTest.PIXEL_COUNT}, inputs),
                Tensor.of(new int[] {dataCount, 10}, targets));
    }

    /// {@summary ミニバッチに[#numberedDataset(int)]のデータの指定した行が順に並ぶことを確かめる．}  
    ///
    /// @param batch ミニバッチ  
    /// @param rows 元のデータでの行の番号  
    private static void assertRows(MnistDataset batch, int... rows) {
        Assertions.assertArrayEquals(new int[] {rows.length, MnistDatasetTest.PIXEL_COUNT}, batch.inputs().shape());
        Assertions.assertArrayEquals(new int[] {rows.length, 10}, batch.targets().shape());

        // 画素と正解のすべての要素を元の行の値と比べる
        for (int i = 0; i < rows.length; i++) {
            for (int j = 0; j < MnistDatasetTest.PIXEL_COUNT; j++) {
                Assertions.assertEquals(rows[i] * MnistDatasetTest.PIXEL_COUNT + j, batch.inputs().get(i, j));
            }
            for (int j = 0; j < 10; j++) {
                Assertions.assertEquals(j == rows[i] ? 1 : 0, batch.targets().get(i, j));
            }
        }
    }

    /// {@summary HTTPサーバーの最上位を指すURIを作る．}  
    ///
    /// @param address 待ち受けているアドレス  
    /// @param port 待ち受けているポート  
    /// @return `/`で終わるURI  
    /// @throws URISyntaxException アドレスからURIを作れない場合  
    private static URI rootUri(InetAddress address, int port) throws URISyntaxException {
        // IPv6のアドレスはURIのコンストラクタが角かっこで囲む
        return new URI("http", null, address.getHostAddress(), port, "/", null, null);
    }

    /// {@summary HTTPサーバーが受け取った要求を記録し，応答を返す．}  
    ///
    /// @param exchange 要求と応答  
    /// @throws IOException 応答を送れない場合  
    private void respond(HttpExchange exchange) throws IOException {
        String path = exchange.getRequestURI().getPath();
        this.requests.add(path);
        Response response = this.responses.get(path);
        try (exchange) {
            // 応答が決められていなければ404を返す
            if (response == null) {
                exchange.sendResponseHeaders(404, -1);
                return;
            }

            exchange.sendResponseHeaders(200, response.contentLength());
            exchange.getResponseBody().write(response.body());
            exchange.getResponseBody().flush();
        }
    }

    /// {@summary 指定したパスでHTTPサーバーがファイルを配るようにする．}  
    ///
    /// @param path 要求のパス  
    /// @param content ファイルの内容  
    private void serve(String path, byte[] content) {
        this.responses.put(path, new Response(content, content.length));
    }

    /// {@summary 保存先のディレクトリにファイルを置く．}  
    ///
    /// @param fileName ファイル名  
    /// @param content ファイルの内容  
    /// @throws IOException ファイルを書き込めない場合  
    private void save(String fileName, byte[] content) throws IOException {
        Files.createDirectories(this.directory);
        Files.write(this.directory.resolve(fileName), content);
    }

    /// {@summary HTTPサーバーを配布元としてデータを読み込む．}  
    ///
    /// @return 読み込んだデータ  
    /// @throws IOException ファイルを取得できなかった場合，ファイルを読み書きできない場合，ファイルの内容をgzipとして展開できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    /// @throws IllegalArgumentException 画像と正解の数字の件数が違う場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([Tensor#setDevice(Device)]を参照)  
    private MnistDataset load() throws IOException, InterruptedException {
        return MnistDataset.load(
                this.directory, this.sources, MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.LABEL_FILE);
    }

    /// {@summary 保存先のディレクトリにあるファイルが画像と正解の数字の2つだけで，どちらの内容も正しいことを確かめる．}  
    ///
    /// @throws IOException ファイルを読めない場合  
    private void assertSavedFiles() throws IOException {
        Assertions.assertEquals(
                List.of(MnistDatasetTest.IMAGE_FILE, MnistDatasetTest.LABEL_FILE), this.savedFileNames());
        Assertions.assertArrayEquals(MnistDatasetTest.imageFile(),
                Files.readAllBytes(this.directory.resolve(MnistDatasetTest.IMAGE_FILE)));
        Assertions.assertArrayEquals(MnistDatasetTest.labelFile(9, 0),
                Files.readAllBytes(this.directory.resolve(MnistDatasetTest.LABEL_FILE)));
    }

    /// {@summary 保存先のディレクトリにあるファイルの名前を返す．}  
    ///
    /// @return 名前の順に並べたファイル名  
    /// @throws IOException ディレクトリを読めない場合  
    private List<String> savedFileNames() throws IOException {
        try (Stream<Path> files = Files.list(this.directory)) {
            return files.map(file -> file.getFileName().toString()).sorted().toList();
        }
    }

    /// {@summary 2枚の画像を持つファイルの内容を作る．}  
    ///
    /// @return gzipで圧縮したIDX形式の画像のファイルの内容  
    /// @throws IOException 圧縮できない場合  
    private static byte[] imageFile() throws IOException {
        // 先頭の16バイトは形式を表す番号，件数，行の数，列の数である
        byte[] header = {0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 28, 0, 0, 0, 28};
        byte[] content = Arrays.copyOf(header, header.length + 2 * MnistDatasetTest.PIXEL_COUNT);

        // 画素は1枚目では0から255まで，2枚目では255から0までを繰り返す
        for (int i = 0; i < MnistDatasetTest.PIXEL_COUNT; i++) {
            content[header.length + i] = (byte) (i % 256);
            content[header.length + MnistDatasetTest.PIXEL_COUNT + i] = (byte) (255 - i % 256);
        }

        return MnistDatasetTest.compress(content);
    }

    /// {@summary 指定した正解の数字を持つファイルの内容を作る．}  
    ///
    /// @param labels 正解の数字．0以上9以下で，127個まで  
    /// @return gzipで圧縮したIDX形式の正解の数字のファイルの内容  
    /// @throws IOException 圧縮できない場合  
    private static byte[] labelFile(int... labels) throws IOException {
        // 先頭の8バイトは形式を表す番号と件数である
        byte[] header = {0, 0, 8, 1, 0, 0, 0, (byte) labels.length};
        byte[] content = Arrays.copyOf(header, header.length + labels.length);

        // 正解の数字を順に並べる
        for (int i = 0; i < labels.length; i++) {
            content[header.length + i] = (byte) labels[i];
        }

        return MnistDatasetTest.compress(content);
    }

    /// {@summary 内容をgzipで圧縮する．}  
    ///
    /// @param content 圧縮する内容  
    /// @return 圧縮した内容  
    /// @throws IOException 圧縮できない場合  
    private static byte[] compress(byte[] content) throws IOException {
        ByteArrayOutputStream compressed = new ByteArrayOutputStream();
        try (OutputStream output = new GZIPOutputStream(compressed)) {
            output.write(content);
        }
        return compressed.toByteArray();
    }
}
