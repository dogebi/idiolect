import AppKit
import CryptoKit
import Foundation

struct AppUpdateInfo: Equatable, Sendable {
    let latestVersion: String
    let tagName: String
    let releaseURL: URL
    let dmgDownloadURL: URL?
    let zipDownloadURL: URL?
    let zipAssetName: String?
    let sha256SumsURL: URL?
    let notes: String
}

enum AppUpdateState: Equatable, Sendable {
    case idle
    case checking
    case upToDate(currentVersion: String)
    case available(AppUpdateInfo)
    case updating(AppUpdateInfo, progress: Double, status: String)
    case failed(String)
}

enum AppUpdateChecker {
    static let latestReleaseAPI = URL(string: "https://api.github.com/repos/CREE1116/idiolect/releases/latest")!
    static let fallbackReleasesPage = URL(string: "https://github.com/CREE1116/idiolect/releases/latest")!

    static var currentVersion: String {
        (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.2.0"
    }

    private struct GitHubReleaseResponse: Decodable {
        struct Asset: Decodable {
            let name: String
            let browserDownloadUrl: String

            enum CodingKeys: String, CodingKey {
                case name
                case browserDownloadUrl = "browser_download_url"
            }
        }

        let tagName: String
        let htmlUrl: String
        let body: String?
        let assets: [Asset]

        enum CodingKeys: String, CodingKey {
            case tagName = "tag_name"
            case htmlUrl = "html_url"
            case body
            case assets
        }
    }

    static func checkLatestRelease() async -> AppUpdateState {
        var req = URLRequest(url: latestReleaseAPI)
        req.timeoutInterval = 10
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("Idiolect/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                return .failed("GitHub 릴리즈 정보를 불러오지 못했습니다.")
            }

            let decoded = try JSONDecoder().decode(GitHubReleaseResponse.self, from: data)
            let latest = normalizedVersion(decoded.tagName)
            let current = normalizedVersion(currentVersion)

            if isNewer(latest, than: current) {
                let dmgAsset = decoded.assets.first { $0.name.hasSuffix(".dmg") }
                let zipAsset = decoded.assets.first { $0.name.hasSuffix(".zip") && $0.name.contains("macos") }
                    ?? decoded.assets.first { $0.name.hasSuffix(".zip") }
                let shaAsset = decoded.assets.first { $0.name == "SHA256SUMS.txt" }
                let info = AppUpdateInfo(
                    latestVersion: latest,
                    tagName: decoded.tagName,
                    releaseURL: URL(string: decoded.htmlUrl) ?? fallbackReleasesPage,
                    dmgDownloadURL: dmgAsset.flatMap { URL(string: $0.browserDownloadUrl) },
                    zipDownloadURL: zipAsset.flatMap { URL(string: $0.browserDownloadUrl) },
                    zipAssetName: zipAsset?.name,
                    sha256SumsURL: shaAsset.flatMap { URL(string: $0.browserDownloadUrl) },
                    notes: decoded.body ?? ""
                )
                return .available(info)
            } else {
                return .upToDate(currentVersion: current)
            }
        } catch {
            return .failed("네트워크 연결을 확인해 주세요.")
        }
    }

    static var canSelfUpdateCurrentBundle: Bool {
        let bundleURL = Bundle.main.bundleURL
        guard bundleURL.pathExtension == "app" else { return false }
        let parentDir = bundleURL.deletingLastPathComponent().path
        return FileManager.default.isWritableFile(atPath: parentDir)
    }

    /// Downloads the release `.zip`, verifies SHA256 against `SHA256SUMS.txt`, extracts via `ditto`,
    /// strips quarantine, spawns an atomic swap-and-relaunch helper, and terminates the current app.
    static func performInAppUpdate(
        info: AppUpdateInfo,
        onProgress: @escaping @Sendable (Double, String) -> Void
    ) async throws {
        guard let zipURL = info.zipDownloadURL else {
            throw NSError(
                domain: "Idiolect.Updater",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "릴리즈에 자동 업데이트용 .zip 파일이 없습니다."]
            )
        }
        let targetAppURL = Bundle.main.bundleURL
        guard targetAppURL.pathExtension == "app", canSelfUpdateCurrentBundle else {
            throw NSError(
                domain: "Idiolect.Updater",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "현재 앱 폴더에 쓰기 권한이 없어 수동(.dmg) 업데이트가 필요합니다."]
            )
        }

        let fm = FileManager.default
        let stagingDir = fm.temporaryDirectory.appendingPathComponent("idiolect-update-\(UUID().uuidString)", isDirectory: true)
        let zipPath = stagingDir.appendingPathComponent("update.zip")
        let extractDir = stagingDir.appendingPathComponent("extracted", isDirectory: true)
        try fm.createDirectory(at: extractDir, withIntermediateDirectories: true)

        do {
            // 1. Stream download .zip with real-time progress
            onProgress(0.05, "v\(info.latestVersion) 다운로드 중...")
            var req = URLRequest(url: zipURL)
            req.timeoutInterval = 120
            req.setValue("Idiolect/\(currentVersion)", forHTTPHeaderField: "User-Agent")

            let (bytes, resp) = try await URLSession.shared.bytes(for: req)
            guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                throw NSError(
                    domain: "Idiolect.Updater",
                    code: (resp as? HTTPURLResponse)?.statusCode ?? -3,
                    userInfo: [NSLocalizedDescriptionKey: "업데이트 파일 다운로드에 실패했습니다."]
                )
            }

            let expected = max(1, resp.expectedContentLength)
            var downloaded = Data()
            if expected > 1 && expected < 200_000_000 {
                downloaded.reserveCapacity(Int(expected))
            }
            var received: Int64 = 0
            var lastEmit: Int64 = 0
            for try await byte in bytes {
                downloaded.append(byte)
                received += 1
                if received - lastEmit >= 32_768 || received == expected {
                    lastEmit = received
                    let frac = min(1.0, Double(received) / Double(expected))
                    let mb = Double(received) / (1024.0 * 1024.0)
                    onProgress(0.05 + frac * 0.67, String(format: "v%@ 다운로드 중 · %.1f MB", info.latestVersion, mb))
                }
            }
            try downloaded.write(to: zipPath, options: .atomic)

            // 2. Verify SHA256 against SHA256SUMS.txt if published
            if let shaURL = info.sha256SumsURL, let assetName = info.zipAssetName {
                onProgress(0.75, "SHA256 무결성 검증 중...")
                var shaReq = URLRequest(url: shaURL)
                shaReq.timeoutInterval = 15
                if let (shaData, shaResp) = try? await URLSession.shared.data(for: shaReq),
                   let shaHttp = shaResp as? HTTPURLResponse, (200...299).contains(shaHttp.statusCode),
                   let shaText = String(data: shaData, encoding: .utf8) {
                    let expectedHash = shaText
                        .split(separator: "\n")
                        .first { $0.contains(assetName) }?
                        .split(whereSeparator: { $0.isWhitespace })
                        .first
                        .map { String($0).lowercased() }
                    if let expectedHash, !expectedHash.isEmpty {
                        let actualHash = SHA256.hash(data: downloaded)
                            .map { String(format: "%02x", $0) }
                            .joined()
                        if actualHash != expectedHash {
                            throw NSError(
                                domain: "Idiolect.Updater",
                                code: -4,
                                userInfo: [NSLocalizedDescriptionKey: "다운로드 파일 SHA256 체크섬이 일치하지 않습니다."]
                            )
                        }
                    }
                }
            }

            // 3. Extract with ditto and strip quarantine attribute
            onProgress(0.84, "압축 해제 및 설치 준비 중...")
            try runSyncTool("/usr/bin/ditto", ["-xk", zipPath.path, extractDir.path])

            let newAppURL = extractDir.appendingPathComponent("Idiolect.app", isDirectory: true)
            let newExec = newAppURL.appendingPathComponent("Contents/MacOS/IdiolectApp")
            guard fm.isExecutableFile(atPath: newExec.path) else {
                throw NSError(
                    domain: "Idiolect.Updater",
                    code: -5,
                    userInfo: [NSLocalizedDescriptionKey: "압축 해제된 번들에서 Idiolect.app을 찾지 못했습니다."]
                )
            }
            _ = try? runSyncTool("/usr/bin/xattr", ["-dr", "com.apple.quarantine", newAppURL.path])

            // 4. Spawn detached atomic swap-and-relaunch helper script
            onProgress(0.96, "업데이트 적용 후 재실행 중...")
            let scriptURL = stagingDir.appendingPathComponent("apply_update.sh")
            let script = """
            #!/bin/sh
            PID="$1"
            SRC="$2"
            DST="$3"
            TMP="$4"
            i=0
            while kill -0 "$PID" 2>/dev/null && [ $i -lt 50 ]; do
              sleep 0.2
              i=$((i + 1))
            done
            BACKUP="${DST}.update-backup.$$"
            rm -rf "$BACKUP"
            if mv "$DST" "$BACKUP" && mv "$SRC" "$DST"; then
              rm -rf "$BACKUP"
            else
              [ -d "$BACKUP" ] && [ ! -d "$DST" ] && mv "$BACKUP" "$DST"
            fi
            rm -rf "$TMP"
            /usr/bin/open "$DST"
            """
            try script.write(to: scriptURL, atomically: true, encoding: .utf8)
            try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: scriptURL.path)

            let helper = Process()
            helper.executableURL = URL(fileURLWithPath: "/bin/sh")
            helper.arguments = [
                scriptURL.path,
                String(ProcessInfo.processInfo.processIdentifier),
                newAppURL.path,
                targetAppURL.path,
                stagingDir.path,
            ]
            helper.standardOutput = FileHandle.nullDevice
            helper.standardError = FileHandle.nullDevice
            try helper.run()

            await MainActor.run {
                NSApplication.shared.terminate(nil)
            }
        } catch {
            try? fm.removeItem(at: stagingDir)
            throw error
        }
    }

    private static func runSyncTool(_ path: String, _ args: [String]) throws {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let msg = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            throw NSError(
                domain: "Idiolect.Updater",
                code: Int(proc.terminationStatus),
                userInfo: [NSLocalizedDescriptionKey: msg.isEmpty ? "\(path) 실행 실패" : msg]
            )
        }
    }

    static func normalizedVersion(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("v") || trimmed.hasPrefix("V") {
            return String(trimmed.dropFirst())
        }
        return trimmed
    }

    static func isNewer(_ candidate: String, than current: String) -> Bool {
        let a = candidate.split(separator: ".").map { Int($0.prefix(while: \.isNumber)) ?? 0 }
        let b = current.split(separator: ".").map { Int($0.prefix(while: \.isNumber)) ?? 0 }
        let count = max(a.count, b.count)
        for i in 0..<count {
            let av = i < a.count ? a[i] : 0
            let bv = i < b.count ? b[i] : 0
            if av != bv {
                return av > bv
            }
        }
        return false
    }
}
