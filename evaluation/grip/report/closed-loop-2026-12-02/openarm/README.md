# OpenArmの手首RGBから把持・持上げ・保持まで

MercuryのRTX 4090で，MuJoCoの右手首カメラ画像を毎回あらためてLiquidAI/d1-2Bに渡した．得られた橙色の箱の矩形で平面位置を補正してから下降・閉指・持上げを行うと，固定12配置すべてで箱を保持した．同じ初期状態から平面位置の補正を無効にした条件では6/12だった．6配置で補正が失敗を成功に変え，逆になった配置はなかった．

| 条件 | 0.4秒保持 | 予定した60回のうち矩形を返した回数 | 非ゼロの平面補正 |
|---|---:|---:|---:|
| 矩形に応じて手先を動かす | 12/12 | 60/60 | 38/60 |
| 同じ時刻に撮影・判定し，水平移動をゼロにする | 6/12 | 60/60 | 0/60 |

補正ありの12配置で箱は38.9–39.4 mm上昇した．無補正の失敗6件のうち5件では持ち上がらず，1件では38.6 mm上昇したものの終了時の片側の指の力がゼロとなり，保持基準を満たさなかった．両条件を通してIK解なしは0回だった．

## 制御と採点

全配置で共通の固定手先位置から開始した．別の固定治具で，把持位置の35 mm上にある教示姿勢とその前後左右各8 mmで矩形を記録し，四つの矩形端がロボットのXY変位にどう応答するかを最小二乗で推定した．本試験では観測，補正，物理シミュレーションを5回繰り返し，毎回移動後に実カメラモデルのRGBを描き直した．どちらの条件も35 mm下降し，0.35秒かけて閉指，0.15秒維持，0.4秒で40 mm持上げ，0.4秒保持した．各試行の箱座標は環境の初期化と独立な物理採点に使用する．視覚方策の入力はd1の矩形であり，目標を移動する際にロボットの現姿勢を読む．

箱の形・色，卓上高さ，照明，物体数，手先姿勢を固定した．新規の初期配置は四つの前後変位と三つの左右変位の直積で，箱のyawを±0.07 radとした．12/12はこの格子に対する結果で，未知物体や別の机での成功率は未測定である．この試験の終点は把持したまま持上げ後0.4秒で，開指・移載は含まない．

## 再実行・原データ

リポジトリのルートで，既存のrun-grip-cuda.py用Python環境を使う．出力先には未作成のディレクトリを指定する．

```bash
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1 MUJOCO_GL=osmesa
runner="$HOME/.cache/uv/environments-v2/run-grip-cuda-2256eb050d965e33/bin/python"
evidence=evaluation/grip/report/closed-loop-2026-12-02/openarm
uv run --no-project --python "$runner" python "$evidence/run.py" /tmp/openarm-closed-loop-replay
uv run --no-project --python "$runner" python "$evidence/score.py" /tmp/openarm-closed-loop-replay /tmp/openarm-closed-loop-score.json
```

[事前条件](protocol.md)，[条件別の全結果](summary.json)，[実行コード](run.py)，[XY補正器](../../../visual_servo.py)，[独立に再採点できる計算式](score.py)を収録した．trialsの各試行に手首画像5枚，モデル原応答，適用変位，TCP位置，終端の接触力，保持中の40時点の観測を保存した．trajectory.npzのstateは初期1時点と50 ms間隔の68時点の全積分状態で，phaseは各時点の工程である．同一配置の2方式は同一の初期積分状態から分岐する．静止時に持ち上がらず，補正すると持ち上がる代表例は配置09である．[補正あり](trials/09-servo/episode.json)・[無補正](trials/09-static/episode.json)
