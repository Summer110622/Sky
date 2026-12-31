# Sky

Sky は Linux x86-64 向けの C++17 推論エンジンです。CLI `apinfer` がモデルを読み込み、
各演算を共有ライブラリに渡します。CPU と CUDA は個別に導入・削除できます。
推論時に Python は不要です。

## CPU で試す

GNU Make と C++17 コンパイラを用意し、リポジトリのルートで実行します。
`make` だけなら本体だけをビルドします。

```sh
make
make cpu-ref
export APINFER_PLUGINS="$PWD/build/installed"
build/apinfer install build/packages/cpu-ref
build/apinfer list
build/apinfer doctor
build/apinfer run examples/source-mlp --expect examples/source-mlp/expected.txt
build/apinfer run examples/source-mlp --plugin cpu-ref
build/apinfer remove cpu-ref
```

サンプルは `linear → relu → linear` の順で実行し、各ノードの提供元と
8 件 × 2 クラスのスコアを表示します。`--expect` は許容誤差を超えると失敗します。
[入力・重みの形式](examples/source-mlp/README.md)

## CUDA を使う

NVIDIA GPU、対応するドライバ、CUDA Toolkit（`nvcc`）が必要です。
CPU プラグインは不要です。上の手順で本体を作成済みなら再ビルドを省けます。

```sh
make core cuda
export APINFER_PLUGINS="$PWD/build/installed"
build/apinfer install build/packages/cuda
build/apinfer run examples/source-mlp --plugin cuda --expect examples/source-mlp/expected.txt
build/apinfer remove cuda
```

`--plugin` を省略すると、対応する候補を優先度順に選びます。
明示指定したプラグインが使えない場合は理由を表示して終了します。
`doctor` はマニフェストと環境を調べます。実際の推論は `run` で確認してください。

## 構成とテスト

| 場所 | 内容 |
| --- | --- |
| [core](core/) | CLI、モデル実行、プラグイン管理 |
| [sdk](sdk/apinfer_plugin.h) | バージョン付き C ABI とテンソルの扱い |
| [plugins/cpu-ref](plugins/cpu-ref/) | C++ の FP32 参照実装 |
| [plugins/cuda](plugins/cuda/) | CUDA C++ の FP32 実装 |
| [tests/legacy](tests/legacy/) | 旧 API の回帰テスト専用コード |

配布単位は `build/packages/<id>/` 内の `plugin.manifest` と `.so` です。
共有ライブラリは本体と同じ権限で動くため、信頼できるものだけを導入してください。

```sh
make check       # GPU 不要。本体、CPU、回帰テスト、CUDA のホスト側算術
make test-cpu    # 一時ディレクトリで導入・自動選択・明示指定・削除を確認
make test-cuda   # GPU 実機で CUDA 単体および同じ導入・削除手順を確認
make test-both   # 両構成のテスト前後で本体の SHA-256 が一致することも確認
```

`run --bench` の A−B は通常実行とプラグイン関数表経由の差です。
両経路とも関数表を通るため、カーネル直呼びとの比較には使えません。

[MIT License](LICENSE)
