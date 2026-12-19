---
name: issue-create
description: "課題や要望をGitHubのissueとして起票する．「issue作って」「〜をissueにして」で起動する．"
---

課題や要望を，`tt-and-tk/tetranous`のissueとして起票する．  

この時点では，ソースの調査と対応方法の決定を行わない．どちらも，issueへの対応(スキル`issue-resolve`)で行う．対応方法とは，課題を解決する手段(どのファイルに何を書くかなど)のうち，ユーザーが求めていないものをいう．作業を親issueとsub-issueに分けることは，対応方法に含めない．  

スキル`issue-resolve`の対応中に，対応中のissueを親issueとしてsub-issueを起票する場合も，この手順で行う．この場合は，親issueを起票せず，対応で調べた結果を各sub-issueの補足に書く．  

作業中は，`docs/workflow.md`の「エージェントの決まり」に従う．  

## 手順

1. issueにしたい内容をユーザーと話し合い，詳しくする  
1. 作業を親issueとsub-issueに分けるかを，`docs/workflow.md`の「issueとPR」に従って決める．分ける場合は，sub-issueの並び(着手する順)と，sub-issueの間の依存を決める．以降の種類・本文・マイルストーンは，issueごとに決める  
1. issueの種類を決める．次の表の種類を上から順に確かめ，最初に当たった種類と，そのラベルに決める．どの種類に当たるか判断できない場合は，本文を下書きする前にユーザーに尋ねる  

   | 種類 | 当たる課題 | ラベル |
   |:-|:-|:-|
   | 不具合 | ソースを動かした結果，または文書の記述どおりに作業した結果が，そのソースや文書が目指す結果と異なる，または異なりうる | `bug` |
   | ドキュメント改善 | 文書の記述どおりに作業すれば目指す結果になるが，記述を読み取りにくい | `documentation` |
   | 機能追加・変更 | ソースや文書が定める動作・手順・決まり，またはソースの構成を，加える・変える・削ることを求める | `enhancement` |

1. タイトルと本文を下書きする．タイトルは，課題の概要が分かる文にする．本文には次の節を置く  
   - 課題: 対応を依頼する動機．種類ごとに次のことを書く  
     - 不具合: 起きている，または起きうる事象．原因となる不備は補足に書く  
     - ドキュメント改善: 読み手が読み取りにくい点  
     - 機能追加・変更: 今の動作・手順・決まり・構成による不便や不満  
   - ゴール: 課題を解決した後に，利用者や読み手から見て成り立つ状態．対応方法によらず成り立つ状態として書く．対応後に達成したかを判定できる具体さで書く  
   - 補足: 不具合の再現条件と原因となる不備，対応方法の案など．無ければ節ごと省く  
1. 作業が`docs/roadmap.md`のある段階の範囲に入る場合だけ，その段階のマイルストーンを付ける．どの段階の範囲にも入らない場合は，マイルストーンを付けず，次の手順へ進む．付ける場合は，次のコマンドで既にあるマイルストーンを調べる．段階の節の見出しの全文と同じ名前のものがあれば，その番号を控える．無ければ，作ることを次の手順の承認に含める．作るマイルストーンの名前は段階の節の見出しの全文とし，説明欄には`docs/roadmap.md`の該当する節へのリンクだけを書く  

   ```
   gh api "repos/tt-and-tk/tetranous/milestones?state=all" --jq '.[] | {number, title, state}'
   ```

1. タイトル・本文・ラベル・マイルストーン(作る場合はその名前と説明欄)をユーザーに示し，承認を得る．分ける場合は，sub-issueの並びと依存も示す  
1. マイルストーンを作る場合は，次のコマンドで作り，出力された番号を控える  

   ```
   gh api repos/tt-and-tk/tetranous/milestones -F title=@"<スクラッチパッド>/milestone-title.txt" -F description=@"<スクラッチパッド>/milestone-description.md" --jq .number
   ```

1. タイトルと本文をファイルに書き出し，次のコマンドで作り，出力された番号と`id`を控える．マイルストーンを付けない場合は，`-F milestone=<番号>`を除く．分ける場合は，親issueを先に作り，sub-issueを着手する順に作る  

   ```
   gh api repos/tt-and-tk/tetranous/issues -F title=@"<スクラッチパッド>/issue-title.txt" -F body=@"<スクラッチパッド>/issue-body.md" -f "labels[]=<ラベル>" -F milestone=<番号> --jq '{html_url, number, id}'
   ```

1. 分ける場合は，次のコマンドで，sub-issueを着手する順に親issueに結び付け，sub-issueの間の依存を結び付ける．どちらのコマンドも，結び付けるissueを番号ではなく`id`で渡す  

   ```
   gh api repos/tt-and-tk/tetranous/issues/<親issueの番号>/sub_issues -F sub_issue_id=<sub-issueのid> --jq .html_url
   gh api repos/tt-and-tk/tetranous/issues/<依存する側の番号>/dependencies/blocked_by -F issue_id=<依存先のid> --jq .html_url
   ```

1. 作ったissueのURLをユーザーに伝える  

## 本文の書き方

- 各記述が，確かめた事実か，確かめていない推測や案かが分かるように書く．推測や案は「〜と思われる」「〜ではないか」のように書く  
- ユーザーから聞いた事柄は，ユーザーが示したことが分かるように書く  
- 親issueには，作業全体の課題とゴールを書く．sub-issueの一覧は書かない(GitHubが親issueに表示する)  
- sub-issueには，そのsub-issueの範囲のゴールと，親issueに無い事柄を書く．課題は，親issueを参照する形で書いてよい  
