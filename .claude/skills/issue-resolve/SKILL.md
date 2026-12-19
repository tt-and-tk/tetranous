---
name: issue-resolve
description: "GitHubのissueに対応する(調査・仕様と方針の決定・修正・PRの作成・レビューへの対応・マージ後の後始末)．1回の実行で1つのissueを扱う．「issue #Nに対応して」「#Nを直して」で起動する．"
---

`tt-and-tk/tetranous`のissueに対応する．作業中は，`docs/workflow.md`の「エージェントの決まり」に従う．  

手順1〜6は続けて行う．手順7〜9は，「PRの監視」のイベントかユーザーの連絡をきっかけに行う．  

# 手順

## 1. issueを読む

本文とコメントの両方を読む．本文とコメントが食い違う場合は，新しいコメントを優先する．  

```
gh api repos/tt-and-tk/tetranous/issues/<番号> --jq '{title, state, labels: [.labels[].name], milestone: .milestone.title, body}'
gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments --jq '.[] | {created_at, body}'
```

## 2. 調査する

修正の対象のファイルを特定する．issueに推測が書かれている場合は，事実かどうかを確かめる．  

## 3. 仕様と方針を決める

### 3.1 修正後の仕様

修正後の仕様とは，このissueの対応で加える・変える・削る動作・手順・決まりをいう．  

1. issueのゴールを満たす仕様の候補を挙げる．issueに案が書かれていれば，その案も候補に含める  
1. 候補ごとに利点と欠点を添え，推奨する候補を示して，ユーザーに選んでもらう．候補が1つの場合も，その候補で進めるかを尋ねる  

### 3.2 修正方針

修正方針には，次のものを書く．各事項は1つに決めて書き，Claudeだけで決められない事項は，ユーザーに尋ねてから決める．  

- ソースや文書のうち，どの役割を持つ部分をどのように直すか  
- 新しく付ける名前と，`docs/conventions.md`の「名前」に従って確かめた結果  
- 加える・消すものが最初からあった(無かった)としたら，どの形で書くか  
- ユーザーが自然に考えうる別案を採らない場合は，その理由  

### 3.3 設計レビュー

修正方針を立てたら，`claude -p`で設計レビューを1回行う．設計レビューの後にユーザーが仕様を変え，方針を立て直した場合は，もう1回だけ行う．  

依頼文言には，次のものを書く．  

- 対象のissueの番号  
- 修正後の仕様(ユーザーと決めたもの)と修正方針  
- 関連するファイルのパス  
- 確かめてほしい観点: 方針が仕様とゴールを実現しているか・考慮漏れ，最初からその機能や決まりがあったら(無かったら)どう書くべきかを検討できているか，既存のソースや文書との整合性  
- 指摘は重要なものに絞ること，仕様への異論は方針への指摘と分けて書くこと  
- 読み取りだけを行い，ファイルを変えないこと  
- 次のコマンドで，issueを読んでよいこと(記載どおりの形で実行すること)  
    - `gh api repos/tt-and-tk/tetranous/issues/<番号>`  
    - `gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments`  

次の形で呼び出す．モデルは「レビューのモデル」に従って選ぶ．`--allowedTools`の許可は，記載と完全に一致するコマンドにだけ効く．依頼文言のコマンドと同じ形で書く．  

```
claude -p --model <モデル> --allowedTools "Bash(gh api repos/tt-and-tk/tetranous/issues/<番号>)" "Bash(gh api --paginate repos/tt-and-tk/tetranous/issues/<番号>/comments)" < "<スクラッチパッド>/request-design.md"
```

指摘は，方針に反映する前にユーザーに示す．指摘ごとに，Claudeの対応案を添える．反映するかどうかは，ユーザーが決める．  

### 3.4 承認

調査の結果・修正後の仕様・修正方針をユーザーに示し，承認を得る．承認の後は，手順4〜6を続けて行う．  

## 4. 修正してPRを作る

1. mainを最新にしてから，ブランチを作る．ブランチの作成と，`git add`・`git commit`は，別のコマンドで実行する  

   ```
   git checkout main
   git pull
   git checkout -b fix/issue-<番号>-<内容を表す短い語句>
   ```

1. 修正方針に従って修正する．`docs/conventions.md`に従って書く．方針に無い構成や名前を決めるときは，`docs/conventions.md`の「名前」と「書き方の考え方」に従う  
1. コミットしてpushする．コミットメッセージには，何を変えたかと，その変更で決めた事柄とその理由を書き，最後に`Related to tt-and-tk/tetranous#<番号>`を書く  

   ```
   git add <変えたファイル>
   git commit -F "<スクラッチパッド>/commit-message.txt"
   git push -u origin HEAD
   ```

1. draftのPRを作る．本文には，`Closes tt-and-tk/tetranous#<番号>`と，変更内容と，ユーザーと決めた事柄を書く  

   ```
   gh api repos/tt-and-tk/tetranous/pulls -F title=@"<スクラッチパッド>/pr-title.txt" -f head=<ブランチ名> -f base=main -F body=@"<スクラッチパッド>/pr-body.md" -F draft=true --jq .html_url
   ```

1. 「PRの監視」を始める  

## 5. 自動レビュー

`claude -p`で自動レビューを1回行う．観点ごとに別の`claude -p`を呼び，並行して実行する．行う観点は，次の表の「行う場合」に当たるものである．  

| 観点 | 確かめること | 行う場合 |
|:-|:-|:-|
| 最初から | 加えた・消したものが最初からあった(無かった)としたら，どの形で書くべきかを検討できているか | 常に |
| 不具合 | 処理の誤り，境界の値，例外の扱い | ソースを変えたとき |
| テスト | 加えた処理にテストがあるか．微分を持つ演算に勾配チェックのテストがあるか | ソースを変えたとき |
| 整合性 | ほかのソースや文書との食い違い，直し漏れ | 常に |
| 規約 | `docs/conventions.md`に従っているか | 常に |
| 新しい読み手の理解 | 経緯を知らない人が読んで，意味が一通りに定まるか | 文書かコメントを書いたとき |

依頼文言には，次のものを書く．  

- レビューの対象: `git diff main...HEAD`で取得できる変更と，変更の影響を受けるファイル  
- 観点と，確かめること  
- 読み取りだけを行い，ファイルを変えないこと  
- 指摘ごとに，該当箇所・理由・直し方の案を書くこと．指摘が無ければ「なし」と書くこと  

次の形で呼び出す．モデルは「レビューのモデル」に従って選ぶ．  

```
claude -p --model <モデル> < "<スクラッチパッド>/request-review-<観点>.md" > "<スクラッチパッド>/review-<観点>.md"
```

指摘に対応するかどうかは，Claudeが決める．対応した修正は，観点の名前をコミットメッセージに含めてコミットする．対応しなかった指摘と，その理由は控えておき，手順6でユーザーに伝える．今回の変更と関係の無い既存の不具合を見つけた場合は，スキル`issue-create`での起票をユーザーに提案する．  

## 6. 人間レビューを依頼する

1. PRの本文を，最終的に決まった仕様と変更内容に書き直す  

   ```
   gh api -X PATCH repos/tt-and-tk/tetranous/pulls/<PR番号> -F body=@"<スクラッチパッド>/pr-body.md" --jq .html_url
   ```

1. CIの結果を確かめる．失敗していれば，手順8を行ってから次へ進む．実行中なら，終わるのを待つ  

   ```
   gh api repos/tt-and-tk/tetranous/commits/<ブランチ名>/check-runs --jq '.check_runs[] | {name, status, conclusion}'
   ```

1. PRのURLと，自動レビューで対応しなかった指摘とその理由をユーザーに伝え，人間レビューを依頼する  

## 7. 人間レビューに対応する

PRへのコメントのうち，1行目が`🤖 自動投稿`でないものを，人間レビューの指摘として扱う．指摘は次のコマンドで読む．  

```
gh api --paginate repos/tt-and-tk/tetranous/pulls/<PR番号>/comments --jq '.[] | {id, path, line, in_reply_to_id, body}'
gh api --paginate repos/tt-and-tk/tetranous/issues/<PR番号>/comments --jq '.[] | {id, body}'
gh api --paginate repos/tt-and-tk/tetranous/pulls/<PR番号>/reviews --jq '.[] | select(.body != "") | {id, body}'
```

1. 質問や相談のコメントには，直す前にチャットで答え，ユーザーと方針を決める  
1. 直す指摘は，修正してコミットし，pushする．コミットメッセージには，「人間レビュー:」を付ける  
1. 各指摘のスレッドに，どのコミットでどう直したかを返信する  

   ```
   gh api repos/tt-and-tk/tetranous/pulls/<PR番号>/comments/<コメントのid>/replies -F body=@"<スクラッチパッド>/reply-<コメントのid>.md" --jq .html_url
   ```

1. 仕様が変わった場合は，PRの本文も書き直す．修正が大きかった場合は，その旨をチャットでユーザーに伝える  

## 8. CIの失敗に対応する

1. 失敗したジョブのログを読み，原因を突き止める  
1. このPRの変更が原因なら，直してpushする  
1. このPRの変更が原因でない場合(mainでも同じように失敗する場合など)は，ユーザーに伝えて，どうするかを相談する  

テストを飛ばす・無効にする・消すことで，CIを通さない．  

## 9. マージ後の後始末

1. PRがマージされ，issueが閉じたことを確かめる  

   ```
   gh api repos/tt-and-tk/tetranous/pulls/<PR番号> --jq .merged
   gh api repos/tt-and-tk/tetranous/issues/<番号> --jq .state
   ```

1. mainを最新にして，作業ブランチを消す．`git branch -d`が失敗した場合は，ブランチを残したことをユーザーに伝える  

   ```
   git checkout main
   git pull
   git branch -d <ブランチ名>
   ```

1. このPRで`docs/roadmap.md`の段階を変えていた場合は，`docs/workflow.md`の「段階とマイルストーン」に従って，マイルストーンを合わせる  

# PRの監視

PRの監視とは，`subscribe_pr_activity`ツールで，PRのイベント(コメント・レビュー・CIの結果・マージなど)をセッションの会話に届けさせることをいう．このツールを使えないセッションでは，イベントの代わりにユーザーの連絡をきっかけにする．  

届いたイベントは，次のように扱う．  

| イベント | 扱い |
|:-|:-|
| 1行目が`🤖 自動投稿`のコメント | 何もしない |
| ほかのコメント・レビュー | 手順7を行う |
| CIの失敗 | 手順8を行う |
| PRのマージ | 手順9を行う |
| マージされずに閉じられた | ユーザーに伝える |

# レビューのモデル

レビューには，作業しているClaudeと違うモデルを使う．作業しているClaudeのモデルは，`get_session`ツールが返す`session_context.model`で確かめる．使えない場合は，システムプロンプトに示されたモデルで判断する．  

| 使う場面 | モデル | 作業しているClaudeと同じ場合 |
|:-|:-|:-|
| 設計レビューと，自動レビューの「最初から」「不具合」「整合性」 | `fable` | `opus` |
| 自動レビューの「テスト」「規約」「新しい読み手の理解」 | `sonnet` | `opus` |
