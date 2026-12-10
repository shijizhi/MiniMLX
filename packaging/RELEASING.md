# MiniMLX 发布操作手册

本文记录 MiniMLX 在 Apple Silicon Mac 上已采用的正式发布流程。发布顺序是：源码与测试就绪 → 构建签名 DMG → Apple 公证并附加票据 → 验证 DMG → 创建并推送版本标签 → 创建 GitHub Release 并上传 DMG 与校验文件。

## 重要约定

- GitHub Release 标题固定为 `MiniMLX v<版本号>`，例如 `MiniMLX v0.1.6`。标题只包含产品名和版本号；功能、模型名称和优化说明写入发布正文，不追加到标题或正文首行的版本标题。
- 版本号必须由 `tools/version.py` 统一管理，Rust workspace、Python 包、运行时版本和 DMG 文件名保持一致。
- 只有准备好正式安装包后才创建并推送版本标签。打包或公证尚未完成时，不要先推标签。
- `-test` DMG 是 ad-hoc 测试包，不能作为公开发布文件。
- Git 推送凭据与 GitHub CLI (`gh`) 凭据分开。`git push` 成功不代表 `gh release create` 可以使用。
- 公证成功的旧 DMG 只能作为历史记录，不能改名或替代新版本；代码或包内容变化后必须重新构建和公证。

## 0. 先检查已经存在的发布资产与凭据

先查看版本、标签、工作区和历史安装包，避免重复生成凭据或覆盖文件：

```bash
cd /Users/jizhishi/mycode/ai/minimlx
.venv/bin/python tools/version.py
git status --short
git tag --list 'v*' --sort=-version:refname | head
ls -lh dist/*.dmg dist/*.sha256 2>/dev/null
```

本仓库已有 `dist/MiniMLX-0.1.0-arm64.dmg`、`0.1.1` 和 `0.1.2` 历史包；其中 `0.1.2` DMG 检查到 Team ID `738MTSH3S9` 和 stapled notarization ticket。这证明本项目以前完成过正式签名/公证发布。遇到钥匙串检测异常时，先检查历史资产、钥匙串列表和 notarytool profile，再判断哪个凭据确实不可用；不要只凭一次 `security find-identity` 输出就让维护者重新创建证书。

```bash
security list-keychains -d user
security find-identity -v -p codesigning
xcrun notarytool history --keychain-profile MiniMLX-Notary
```

如果历史 DMG 在本机，可确认签名元信息和公证票据：

```bash
codesign -dv --verbose=4 "dist/MiniMLX-0.1.2-arm64.dmg" 2>&1
xcrun stapler validate "dist/MiniMLX-0.1.2-arm64.dmg"
```

如果系统报告身份或 profile 不可用，先确认登录钥匙串是否解锁、`security list-keychains` 指向的是否为平时发布所用钥匙串，以及是否在之前成功发布的那台 Mac/用户账户环境中。不要把 ad-hoc 包当成签名、公证问题的替代方案。

## 1. 确定版本并提交源码

版本使用三段式，例如 `0.1.3`。需要更改时运行：

```bash
.venv/bin/python tools/version.py 0.1.3
.venv/bin/python tools/version.py
cargo metadata --locked --offline --no-deps --format-version 1 >/dev/null
git diff --check
```

更新 `packaging/RELEASE_NOTES.md`，确认内容与本次实际支持和验证范围一致。运行本次改动对应的验收检查，审阅差异后提交：

```bash
git status --short
git diff
git add <本次发布涉及的文件>
git commit -m "Release MiniMLX 0.1.3"
git push origin main
```

提交并推送源码本身不会创建 GitHub Release，也不需要先推版本标签。

## 2. 构建正式签名 DMG

在过去用于正式发布的 Mac 上构建。脚本默认读取本机 Python 3.13 Framework 和项目 `.venv`，会生成 `dist/MiniMLX-<版本>-arm64.dmg` 及 `.sha256`，并拒绝覆盖已有文件。

```bash
MINIMLX_SIGN_IDENTITY="<本机有效的 Developer ID Application 身份或指纹>" \
  bash tools/package_macos.sh
```

身份值应来自当前发布钥匙串的 `security find-identity -v -p codesigning`。如果旧 DMG 已有公证票据但身份列表暂时为空，先完成本节前的钥匙串/profile 检查，并回到之前成功发布所用的账户和钥匙串环境排查；不要继续生成正式包，也不要把 ad-hoc 测试包上传。

构建后确认应用和 DMG 签名有效，并检查包内运行时、版本号、许可证和依赖：

```bash
codesign --verify --strict --verbose=2 "dist/MiniMLX-0.1.3-arm64.dmg"
```

如果未设置有效签名身份，脚本会生成 `-test` 包并明确标注为不可发布。

## 3. 公证、附加票据并更新校验和

使用已配置的 `MiniMLX-Notary` 钥匙串 profile：

```bash
release_version="$(.venv/bin/python tools/version.py)"
bash tools/notarize_macos.sh "dist/MiniMLX-${release_version}-arm64.dmg"
xcrun stapler validate "dist/MiniMLX-${release_version}-arm64.dmg"
(cd dist && shasum -a 256 -c "MiniMLX-${release_version}-arm64.dmg.sha256")
```

公证脚本会等待 Apple 处理、staple 票据、验证票据并重新生成 SHA-256 文件。若提交失败，使用返回的 Submission ID 查询：

```bash
xcrun notarytool log "$SUBMISSION_ID" --keychain-profile MiniMLX-Notary
```

如果 `notarytool` 报 profile/keychain 错误，先检查 `security list-keychains -d user` 和 profile 名称；不要直接推断 Apple Developer 账号或证书已失效，也不要把密码写入仓库或聊天。

## 4. 验证安装包

至少确认签名、公证票据、SHA-256、DMG 内 app 版本与发布说明相符。在另一台或干净的 Apple Silicon Mac 上安装验证用户可见的核心流程。未实际测试的模型或硬件组合要在发布说明中如实标记，不扩大验收结论。

```bash
release_version="$(.venv/bin/python tools/version.py)"
test -f "dist/MiniMLX-${release_version}-arm64.dmg"
xcrun stapler validate "dist/MiniMLX-${release_version}-arm64.dmg"
(cd dist && shasum -a 256 -c "MiniMLX-${release_version}-arm64.dmg.sha256")
```

## 5. 创建并推送版本标签

只有源码、DMG、公证票据和校验和都核验完毕后，才在实际发布提交上创建标签。先确认当前 HEAD 正是打包所用提交：

```bash
release_version="$(.venv/bin/python tools/version.py)"
git status --short
git rev-parse HEAD
git tag -a "v${release_version}" -m "MiniMLX ${release_version}"
git push origin "v${release_version}"
```

发布版本确认前，不要创建或推送标签。如果标签推错，先停止后续发布并核实远端状态，再明确修正；不要留下错误版本标签。

## 6. 创建 GitHub Release 并上传资产

检查 `gh` 登录状态：

```bash
gh auth status
```

当 `gh` 已登录且有仓库写入权限时，用 CLI 创建 Release 并上传 DMG 与 SHA-256：

```bash
release_version="$(.venv/bin/python tools/version.py)"
gh release create "v${release_version}" \
  "dist/MiniMLX-${release_version}-arm64.dmg" \
  "dist/MiniMLX-${release_version}-arm64.dmg.sha256" \
  --title "MiniMLX v${release_version}" \
  --notes-file packaging/RELEASE_NOTES.md
```

`gh auth status` 失败表示 CLI 凭据需要重新认证；它与 Git HTTPS push 使用的凭据不是同一状态。通过 `gh auth login -h github.com` 完成认证后再运行发布命令。若使用 GitHub 网页作为后备方式，应只在已验证 DMG 和标签后创建 Release，并上传同一对文件；不需要通过网页重新上传源码仓库。

最后检查 GitHub Release 页面上的标签、版本说明、DMG 和 SHA-256 均匹配，再告知发布完成。
