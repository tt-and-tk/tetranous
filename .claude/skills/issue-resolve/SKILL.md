---
name: issue-resolve
description: "GitHubのissueに対応する．1回の実行で1つのissueを扱う．「issue #Nに対応して」「#Nを直して」で起動する．"
---

`tt-and-tk/tetranous`のissueに対応する．作業中は，`docs/workflow.md`の「エージェントの決まり」に従う．  

対応は，issueごとに作る作業ツリー(「作業ツリー」の節を参照)の中で行う．元の作業ツリーのブランチと内容は，対応の間に変えない．  

## 手順

この手順は，対応するissueが親issueでなく，依存先がすべて閉じていることを前提とする．  

### 1. issueを読む

本文とコメントの両方を読む．本文とコメントが食い違う場合は，新しいコメントを優先する．  

```
gh api repos/tt-and-tk/tetranous/issues/<番号> --jq '{title, state, labels: [.labels[].name], milestone: .milestone.title, sub_issue_count: .sub_issues_summary.total, body}'
gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments --jq '.[] | {created_at, body}'
```

このissueの親issueと依存先を，次のコマンドで調べる．親issueが無い場合，1つ目のコマンドは404を返す．親issueと依存先があれば，その本文とコメントも，上の2つのコマンドで読む．  

```
gh api repos/tt-and-tk/tetranous/issues/<番号>/parent --jq '{number, title, state}'
gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/dependencies/blocked_by --jq '.[] | {number, title, state}'
```

`sub_issue_count`が0であること(親issueでないこと)と，依存先がすべて閉じていることを確かめる．  

### 2. 作業ツリーに入る

「作業ツリーに入る」を行う．以降の手順は，作業ツリーの中で行う．  

### 3. 調査する

修正の対象のファイルを特定する．issueに推測が書かれている場合は，事実かどうかを確かめる．  

調査の結果，作業が1つのPRに収まらないと分かった場合は，その旨と理由をユーザーに伝える．ユーザーが，このissueを親issueとしてsub-issueに分けると答えたら，次を行う．  

1. 「作業ツリーを消す」を行う  
1. スキル`issue-create`で，このissueを親issueとしてsub-issueを起票する．調べた結果は，各sub-issueの本文の補足の節に書く  
1. sub-issueのどれかに対応することを提案して，このスキルを終える  

### 4. 仕様と方針を決める

#### 4.1 修正後の仕様

修正後の仕様とは，このissueの対応で加える・変える・削る動作・手順・決まりをいう．  

1. issueのゴールを満たす仕様の候補を挙げる．issueに案が書かれていれば，その案も候補に含める  
1. 候補ごとに利点と欠点を添え，推奨する候補を示して，ユーザーに選んでもらう．候補が1つの場合も，その候補で進めるかを尋ねる  

#### 4.2 修正方針

修正方針には，次のものを書く．各事項は1つに決めて書く．エージェントだけで決められない事項は，ユーザーに尋ねてから決める．  

- ソースや文書のうち，どの役割を持つ部分をどのように直すか  
- 新しく付ける名前と，`docs/conventions.md`の「名前」に従って確かめた結果  
- 加える・消すものが最初からあった(無かった)としたら，どの形で書くか  
- ユーザーが自然に考えうる別案を採らない場合は，その理由  

#### 4.3 設計レビュー

修正方針を立てたら，`claude -p`で設計レビューを1回行う．設計レビューの後にユーザーが仕様を変え，方針を立て直した場合は，もう1回だけ行う．  

依頼文言には，次のものを書く．  

- 対象のissueの番号  
- 修正後の仕様(ユーザーと決めたもの)と修正方針  
- 関連するファイルのパス  
- 確かめてほしい観点: 方針が仕様とゴールを実現しているか・考慮漏れ，最初からその機能や決まりがあったら(無かったら)どう書くべきかを検討できているか，既存のソースや文書との整合性  
- 指摘は重要なものに絞ること  
- 仕様への異論は，方針への指摘と分けて書くこと  
- 読み取りだけを行い，ファイルを変えないこと  
- 次のコマンドで，このissueと，その親issue・依存先を読んでよいこと(記載どおりの形で実行すること)．`<番号>`には，それぞれのissueの番号を入れる  
    - `gh api repos/tt-and-tk/tetranous/issues/<番号>`  
    - `gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments`  

次の形で呼び出す．モデルは「レビューのモデル」に従って選ぶ．`--allowedTools`には，依頼文言のコマンドをすべて，同じ形で書く．  

```
claude -p --model <モデル> --allowedTools "Bash(gh api repos/tt-and-tk/tetranous/issues/<番号>)" "Bash(gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments)" < "<スクラッチパッド>/request-design.md"
```

指摘は，方針に反映する前にユーザーに示す．指摘ごとに，エージェントの対応案を添える．反映するかどうかは，ユーザーが決める．  

#### 4.4 承認

調査の結果・修正後の仕様・修正方針をユーザーに示し，承認を得る．承認の後は，手順5〜7を続けて行う．承認の前に対応をやめる場合は，「対応をやめる」を行う．  

### 5. 修正してPRを作る

1. 修正方針のとおりに，`docs/conventions.md`に従って修正する．方針に無い構成や名前を決めるときは，`docs/conventions.md`の「名前」と「書き方の考え方」に従う  
1. コミットしてpushする．コミットメッセージの最後には，`Related to tt-and-tk/tetranous#<番号>`を書く  

   ```
   git add <変えたファイル>
   git commit -F "<スクラッチパッド>/commit-message.txt"
   git push -u origin HEAD
   ```

1. draftのPRを作る．本文には，`Closes tt-and-tk/tetranous#<番号>`と，変更内容と，ユーザーと決めた事柄を書く．PRの本文を書き直すときも，`Closes`の行は残す．このissueに親issueがある場合は，1つ目のコマンドで親issueのsub-issueを調べる．このissueのほかに閉じていないsub-issueが無ければ，ユーザーに確かめたうえで，親issueの`Closes`も書く．PRは，2つ目のコマンドで作る  

   ```
   gh api --paginate repos/tt-and-tk/tetranous/issues/<親issueの番号>/sub_issues --jq '.[] | {number, title, state}'
   gh api repos/tt-and-tk/tetranous/pulls -F title=@"<スクラッチパッド>/pr-title.txt" -f head=<ブランチ名> -f base=main -F body=@"<スクラッチパッド>/pr-body.md" -F draft=true --jq .html_url
   ```

1. 「PRの監視」を始める  

### 6. 自動レビューを行う

「自動レビュー」を行う．自動レビューの結果は，自動レビューを終えたときではなく，手順7でまとめてユーザーに伝える．  

### 7. 人間レビューを依頼する

1. PRの本文を，最終的に決まった仕様と変更内容に書き直す  

   ```
   gh api -X PATCH repos/tt-and-tk/tetranous/pulls/<PR番号> -F body=@"<スクラッチパッド>/pr-body.md" --jq .html_url
   ```

1. 次のコマンドでCIの結果を確かめる．結果に応じて，次のように進める  
    - すべて成功している: 次へ進む  
    - 実行中: 終わってから確かめ直す  
    - 失敗している: 「CIの失敗への対応」を行ってから，確かめ直す  
    - CIの結果が1件も無い: 数分待ってから確かめ直す  

   ```
   gh api repos/tt-and-tk/tetranous/commits/<ブランチ名>/check-runs --jq '.check_runs[] | {name, status, conclusion}'
   ```

1. PRのdraftを解除する．クラウドのセッションでは1つ目の，それ以外では2つ目のコマンドを使う  

   ```
   gh api -X POST repos/tt-and-tk/tetranous/pulls/<PR番号>/ccr/ready_for_review
   gh pr ready <PR番号> --repo tt-and-tk/tetranous
   ```

1. PRのURLと，自動レビューの結果(対応した修正のコミットと，対応しなかった指摘とその理由)をユーザーに伝え，人間レビューを依頼する  

## PRのイベントへの対応

### PRの監視

PRの監視とは，`subscribe_pr_activity`ツールで，PRのイベント(コメント・レビュー・CIの結果・マージなど)をセッションの会話に届けさせることをいう．このツールを使えないセッションでは，イベントの代わりにユーザーの連絡をきっかけにする．  

届いたイベントは，次のように扱う．  

| イベント | 扱い |
|:-|:-|
| 1行目が`🤖 自動投稿`のコメント | 何もしない |
| ほかのコメント・レビュー(人間レビューの指摘) | 「人間レビューへの対応」を行う |
| CIの失敗 | 「CIの失敗への対応」を行う |
| PRのマージ | 「マージ後の後始末」を行う |
| マージされずに閉じられた | ユーザーに伝え，「対応をやめる」を行う |

### 人間レビューへの対応

このissueの作業ツリーにいなければ，先に「作業ツリーに入る」を行う．  

人間レビューの指摘は，次のコマンドで読む．順に，行へのコメント，会話欄のコメント，レビューの本文を取得する．  

```
gh api --paginate repos/tt-and-tk/tetranous/pulls/<PR番号>/comments --jq '.[] | {id, path, line, in_reply_to_id, body}'
gh api --paginate repos/tt-and-tk/tetranous/issues/<PR番号>/comments --jq '.[] | {id, body}'
gh api --paginate repos/tt-and-tk/tetranous/pulls/<PR番号>/reviews --jq '.[] | select(.body != "") | {id, body}'
```

1. 質問や相談のコメントには，直す前にチャットで答え，ユーザーと方針を決める  
1. 修正を求める指摘でも，意図があって今の記述にしている場合は，直さずにその意図をチャットで答え，ユーザーと方針を決める  
1. 直す指摘は，修正してコミットし，pushする．コミットメッセージには，「人間レビュー:」を付ける  
1. 直す指摘の修正をすべてpushしたら，「自動レビュー」を行う  
1. 指摘ごとに，どのコミットでどう直したかを返信する．その指摘で直した箇所を自動レビューの修正でさらに変えた場合は，そのコミットも書く．返信の仕方は，指摘の種類によって分ける  
    - 行へのコメント: スレッドの先頭のコメント(`in_reply_to_id`が無いもの)のidに，次のコマンドで返信する  

      ```
      gh api repos/tt-and-tk/tetranous/pulls/<PR番号>/comments/<コメントのid>/replies -F body=@"<スクラッチパッド>/reply-<コメントのid>.md" --jq .html_url
      ```

    - 会話欄のコメントとレビューの本文: 次のコマンドで，PRにコメントする  

      ```
      gh api repos/tt-and-tk/tetranous/issues/<PR番号>/comments -F body=@"<スクラッチパッド>/reply-<コメントのid>.md" --jq .html_url
      ```

### CIの失敗への対応

このissueの作業ツリーにいなければ，先に「作業ツリーに入る」を行う．  

1. 失敗したジョブのログを読み，原因を突き止める  
1. 原因に応じて，次のように対応する  
    - このPRの変更の誤りが原因: 直してpushする  
    - このPRで決めた仕様と，既存のテストや仕様が食い違うことが原因: ユーザーに伝えて，どちらに合わせるかを相談する  
    - このPRの変更が原因でない(mainでも同じように失敗するなど): ユーザーに伝えて，どうするかを相談する  
1. 修正をpushした場合は，「自動レビュー」を行う  

CIを成功させるために，ユーザーの承認なく仕様を変えてはならない．テストを飛ばす・無効にする・消すことで，CIを成功させてはならない．  

### マージ後の後始末

1. PRがマージされ，issueが閉じたことを確かめる．親issueの`Closes`を書いた場合は，親issueも確かめる  

   ```
   gh api repos/tt-and-tk/tetranous/pulls/<PR番号> --jq .merged
   gh api repos/tt-and-tk/tetranous/issues/<番号> --jq .state
   ```

1. このPRで`docs/roadmap.md`の段階を加えた・消した・名前を変えた場合は，マイルストーンを合わせる．段階は，作業ツリーの`docs/roadmap.md`で読む．マイルストーンの名前と説明欄は，スキル`issue-create`で作るときと同じ形にする．マイルストーンを消す・名前を変えるときは，ユーザーの承認を得る  
1. 「作業ツリーを消す」を行う  

## 自動レビュー

このissueの変更をpushしたら，`claude -p`で自動レビューを行う．一続きの修正を複数のコミットでpushするときは，すべてpushした後に1回だけ行う．自動レビューの指摘に対応した修正には，自動レビューを行わない．  

### 基準のコミット

自動レビューの対象は，基準のコミットからHEADまでの変更である．基準のコミットは，`<スクラッチパッド>/review-base-issue-<番号>.txt`の有無で決める．  

- ファイルがある: ファイルに書いたコミット  
- ファイルが無い: `git merge-base origin/main HEAD`のコミット  

ファイルには，前回の自動レビューを終えたときのHEADを書く(「指摘の扱い」を参照)．  

### 観点と呼び出し方

観点ごとに別の`claude -p`を呼び，並行して実行する．行う観点は，次の表の「行う場合」に，対象の変更が当たるものである．  

| 観点 | 確かめること | 行う場合 |
|:-|:-|:-|
| 最初から | 加えた・消したものが最初からあった(無かった)としたら，どの形で書くべきかを検討できているか | 常に |
| 不具合 | 処理の誤り，境界の値，例外の扱い | ソースを変えたとき |
| テスト | 加えた・変えた処理にテストがあるか．テストの項目に，正常な値・境界の値・例外を投げる場合などの漏れが無いか | ソースを変えたとき |
| 整合性 | ほかのソースや文書との食い違い，直し漏れ | 常に |
| 規約 | `docs/conventions.md`に従っているか | 常に |
| 新しい読み手の理解 | 経緯を知らない人が読んで，意味が一通りに定まるか | 文書かコメントを書いたとき |

依頼文言には，次のものを書く．  

- レビューの対象: `git diff <基準のコミットのハッシュ>..HEAD`で取得できる変更と，変更の影響を受けるファイル  
- この変更でユーザーが求めた事柄と，ユーザーと決めた事柄(人間レビューの指摘の本文など)．それらを元に戻す指摘はしないこと  
- 観点と，確かめること  
- 読み取りだけを行い，ファイルを変えないこと  
- 指摘ごとに，該当箇所・理由・直し方の案を書くこと．指摘が無ければ「なし」と書くこと  

次の形で呼び出す．モデルは「レビューのモデル」に従って選ぶ．  

```
claude -p --model <モデル> < "<スクラッチパッド>/request-review-<観点>.md" > "<スクラッチパッド>/review-<観点>.md"
```

### 指摘の扱い

指摘に対応するかどうかは，エージェントが決める．今回の変更と関係の無い既存の不具合を見つけた場合は，スキル`issue-create`での起票をユーザーに提案する．指摘を受け取った後は，次の順に進める．  

1. 対応する指摘を修正し，観点の名前をコミットメッセージに含めてコミットし，pushする  
1. `git rev-parse HEAD`の値を，`<スクラッチパッド>/review-base-issue-<番号>.txt`に上書きする．修正が無い場合も上書きする  
1. PRの本文が，仕様や変更内容と食い違う場合は書き直す  
1. 自動レビューの結果として，対応した修正のコミットと，対応しなかった指摘とその理由を，チャットでユーザーに伝える  

## 作業ツリー

作業ツリーは，gitのworktree(`git worktree`で管理するチェックアウト)をいう．リポジトリ本体の作業ツリー(`git worktree list`の1行目)を，元の作業ツリーと呼ぶ．issueの作業ツリーは，Claude CodeのEnterWorktreeツールで作る．EnterWorktreeツールを使えないセッションでは，対応を始めない．その旨をユーザーに伝える．  

| 項目 | 値 |
|:-|:-|
| 作業ツリーの名前 | `issue-<番号>-<内容を表す短い語句>` |
| 場所 | 元の作業ツリーの`.claude/worktrees/<作業ツリーの名前>/` |
| ブランチ名 | `worktree-<作業ツリーの名前>`．手順のコマンドの`<ブランチ名>`は，このブランチ名を指す |
| 起点 | origin/main |

### 作業ツリーに入る

1. 別のissueの作業ツリーにいる場合は，ExitWorktreeツールを`action: "keep"`で呼び，元の作業ツリーに戻る．戻れない場合は，その旨をユーザーに伝えて，対応を止める  
1. このissueの作業ツリーとブランチが既にあるかを，次のコマンドで調べる．既にあれば，その名前を作業ツリーの名前とする  

   ```
   git fetch origin
   git worktree list
   git branch -a --list "*worktree-issue-<番号>-*"
   ```

1. 調べた結果に応じて，次のように入る  
    - 作業ツリーがある: EnterWorktreeツールを，`path`に`.claude/worktrees/<作業ツリーの名前>`を渡して呼ぶ  
    - ブランチだけがある: 次のコマンドで作業ツリーを作り直してから，EnterWorktreeツールを`path`で呼ぶ  

      ```
      git worktree prune
      git worktree add .claude/worktrees/<作業ツリーの名前> <ブランチ名>
      ```

    - どちらも無い: EnterWorktreeツールを，`name`に新しい作業ツリーの名前を渡して呼ぶ．入った後に，次のコマンドの2行が同じコミットを表すことを確かめる．異なる場合は，その旨をユーザーに伝えて，対応を止める  

      ```
      git rev-parse HEAD origin/main
      ```

### 作業ツリーを消す

1. このissueの作業ツリーにいる場合は，ExitWorktreeツールを`action: "keep"`で呼び，元の作業ツリーに戻る．`pwd`で，作業ディレクトリが`.claude/worktrees/`の下に無いことを確かめる．下にある場合は，その旨をユーザーに伝えて，この手順を終える  
1. 作業ツリーの`runs/`と`data/cache/`にファイルが無いことを，次のコマンドで確かめる．ファイルが表示された場合は，作業ツリーとブランチを残して，ユーザーに伝える．ユーザーが消してよいと答えた場合だけ，次へ進む  

   ```
   find .claude/worktrees/<作業ツリーの名前>/runs .claude/worktrees/<作業ツリーの名前>/data/cache -type f 2>/dev/null
   ```

1. 作業ツリーのロックを外す．次のコマンドの出力で，作業ツリーの行の後に`locked`の行がある場合だけ，`git worktree unlock`を実行する  

   ```
   git worktree list --porcelain
   git worktree unlock .claude/worktrees/<作業ツリーの名前>
   ```

1. 作業ツリーとブランチを消す．`git branch -d`は，ブランチがマージ済みと判定できない場合(squashマージの後など)に失敗する．コマンドが失敗した場合は，残したものをユーザーに伝える  

   ```
   git worktree remove .claude/worktrees/<作業ツリーの名前>
   git branch -d <ブランチ名>
   ```

1. 元の作業ツリーのブランチは，このissueの変更を含むように更新していないことを，ユーザーに伝える  

### 対応をやめる

PRのマージ以外で対応を終える場合(承認の前にやめる・PRがマージされずに閉じられたなど)は，作業ツリーとブランチを残すか消すかをユーザーに尋ねる．消す場合は，「作業ツリーを消す」を行う．  

## レビューのモデル

レビューには，作業しているエージェントと違うモデルを使う．作業しているエージェントのモデルは，`get_session`ツールが返す`session_context.model`で確かめる．使えない場合は，システムプロンプトに示されたモデルで判断する．  

| 使う場面 | モデル | 作業しているエージェントと同じ場合 |
|:-|:-|:-|
| 設計レビューと，自動レビューの「最初から」「不具合」「整合性」 | `fable` | `opus` |
| 自動レビューの「テスト」「規約」「新しい読み手の理解」 | `sonnet` | `opus` |
