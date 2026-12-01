# 手首カメラで箱をつかむ単発デモ

MuJoCoのOpenArm右腕が，画像内の橙色の箱に手先を合わせ，下降・閉指して40 mm持ち上げ，0.4秒保持する．箱の初期位置をmm単位で変えられる．Linux，BF16に対応するNVIDIA GPU，OSMesa，uvを用いる．初回はスクリプトに固定したPython依存関係とLiquidAI/d1-2Bのチェックポイントを取得する．Mercuryでは既存のローカルキャッシュを使用した．

リポジトリのルートから実行する．出力先には新しいディレクトリを指定する．

```bash
uv run --script run-grip-cuda.py demo --offset-mm 18 -11 --output /tmp/openarm-visible
```

`--offset-mm X Y` は固定治具に対する箱の平面変位である．この値は環境で箱を置くために使う．右腕の初期位置は共通で，制御は手首画像をd1に渡して得た矩形と，事前に保存したカメラ・手先移動の較正値を使う．5回の位置合わせの後，下降直前にも新しく撮影する．どの回でも箱を検出できなければ，開指を維持して停止する．5回補正しても最後の画像から算出した次の補正量が4 mmを超えるときも停止する．

同じ初期位置で箱の外観を透明にしたときの停止は次のコマンドで確認できる．

```bash
uv run --script run-grip-cuda.py demo --offset-mm 18 -11 --hide-target --output /tmp/openarm-invisible
```

各実行は端末に終了状態と結果ファイルの場所を表示する．出力のresult.jsonに各時点の矩形・操作・終了理由，wrist-*.pngに実際の推論入力，trajectory.npzにMuJoCo積分状態を記録する．heldは採点上の物理保持，grasp_failedは把持を試みたが保持条件を満たさなかった場合，abstainedは下降前に見送った場合を表す．

## 実測例

12配置の比較試験に含まれなかったXY変位(+18，−11) mm，yaw 0.1 radで確認した．箱が見えると，5回の補正と最終確認を経て38.94 mm持ち上がり，0.4秒の保持を通過した．同じ箱の外観だけを透明にすると，最初の画像で矩形が返らず，実行工程は初期化と開指停止だけだった．最終の指令角は−0.45 rad，指の実角も−0.4500 radである．本試験は既知高さの卓上にある橙色の箱を対象とした．[把持の原記録](../evaluation/grip/report/closed-loop-2026-12-02/openarm/single-demo/visible/result.json)・[検出不能の原記録](../evaluation/grip/report/closed-loop-2026-12-02/openarm/single-demo/invisible/result.json)・[12配置の比較](../evaluation/grip/report/closed-loop-2026-12-02/openarm/README.md)
