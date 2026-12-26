package tetranous.tensor;

import java.util.ArrayDeque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;

/// {@summary 自動微分の変数か，変数を使った演算の結果を表す計算グラフのノード．}  
///
/// 変数は，[Tensor#withGradient()]で作る，勾配を求める対象のテンソルである．変数は逆伝播の終点なので，入力への辺を持たない．  
///
/// 演算の結果は，自動微分の対象になる入力ごとに辺を1本持つ．例えば，変数同士の積では左右の入力に1本ずつ辺を張る．左右が同じ変数でも辺は2本になる．一方が定数なら，変数への辺だけを持つ．  
final class GradientNode {

    /// {@summary 演算の結果から入力に勾配を伝える辺．}  
    ///
    /// @param input 入力のノード  
    /// @param backward 結果についての勾配から入力についての勾配を求める関数  
    private record Edge(GradientNode input, UnaryOperator<Tensor> backward) {}

    /// {@summary 勾配を伝える辺の一覧．変数では空である．}  
    private final List<Edge> edges;

    /// {@summary 入力への辺を指定してノードを作る．}  
    ///
    /// @param edges 入力への辺の変更できない一覧  
    private GradientNode(List<Edge> edges) {
        this.edges = edges;
    }

    /// {@summary 変数のノードを作る．}  
    ///
    /// @return 新しい変数のノード  
    static GradientNode variable() {
        return new GradientNode(List.of());
    }

    /// {@summary [Tensor#withGradient()]で作った変数を表すかどうかを返す．}  
    ///
    /// @return 変数なら`true`  
    boolean isVariable() {
        return this.edges.isEmpty();
    }

    /// {@summary 入力が1つの演算で，その入力に勾配を伝えるノードを作る．}  
    ///
    /// @param input 入力のノード．計算グラフに含まれない場合は`null`  
    /// @param backward 入力についての勾配を求める関数  
    /// @return 結果のノード．入力が計算グラフに含まれない場合は`null`  
    static GradientNode unary(GradientNode input, UnaryOperator<Tensor> backward) {
        // 入力に勾配を伝えない場合は，結果のノードも作らない
        if (input == null) {
            return null;
        }

        return new GradientNode(List.of(new Edge(input, backward)));
    }

    /// {@summary 入力が2つの演算で，左右の入力にそれぞれ勾配を伝えるノードを作る．}  
    ///
    /// @param left 左の入力のノード．計算グラフに含まれない場合は`null`  
    /// @param leftBackward 左の入力についての勾配を求める関数  
    /// @param right 右の入力のノード．計算グラフに含まれない場合は`null`  
    /// @param rightBackward 右の入力についての勾配を求める関数  
    /// @return 結果のノード．どちらの入力も計算グラフに含まれない場合は`null`  
    static GradientNode binary(GradientNode left, UnaryOperator<Tensor> leftBackward,
            GradientNode right, UnaryOperator<Tensor> rightBackward) {

        // 計算グラフに含まれる入力にだけ辺を張る
        if (left == null) {
            return GradientNode.unary(right, rightBackward);
        } else if (right == null) {
            return GradientNode.unary(left, leftBackward);
        }

        return new GradientNode(List.of(new Edge(left, leftBackward), new Edge(right, rightBackward)));
    }

    /// {@summary このスカラーから逆伝播し，変数ごとの勾配を返す．}  
    ///
    /// @return このスカラーの計算に使った変数から勾配への対応  
    /// @throws ArithmeticException 逆伝播の途中でNaNが生じる場合  
    Map<GradientNode, Tensor> backward() {

        // このノード自身についての勾配を1とする
        Map<GradientNode, Integer> remaining = this.countUses();
        Map<GradientNode, Tensor> gradients = new IdentityHashMap<>();
        gradients.put(this, Tensor.scalar(1));
        ArrayDeque<GradientNode> ready = new ArrayDeque<>();
        ready.add(this);

        // すべての経路から勾配が届いたノードから順に，入力に勾配を伝える
        while (!ready.isEmpty()) {
            GradientNode node = ready.remove();

            // 変数の勾配は結果として残す
            if (node.isVariable()) {
                continue;
            }

            // 各入力の勾配に，この辺を通る分を加える
            Tensor gradient = gradients.remove(node);
            for (Edge edge : node.edges) {
                gradients.merge(edge.input(), edge.backward().apply(gradient), Tensor::add);

                // 最後の辺からの勾配が届けば，逆伝播の対象に加える
                if (remaining.merge(edge.input(), -1, Integer::sum) == 0) {
                    ready.add(edge.input());
                }
            }
        }

        return gradients;
    }

    /// {@summary このノードの計算で，各ノードを直接の入力として使う回数を数える．}  
    ///
    /// @return 入力のノードから回数への対応  
    private Map<GradientNode, Integer> countUses() {
        Map<GradientNode, Integer> counts = new IdentityHashMap<>();
        ArrayDeque<GradientNode> pending = new ArrayDeque<>();
        pending.add(this);

        // 各ノードから入力に向かう辺を1回ずつ数える
        while (!pending.isEmpty()) {
            for (Edge edge : pending.remove().edges) {

                // 入力を初めて見つけたときだけ，探索の対象に加える
                if (counts.merge(edge.input(), 1, Integer::sum) == 1) {
                    pending.add(edge.input());
                }
            }
        }

        return counts;
    }
}
