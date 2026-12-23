// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MossKit",
    platforms: [.macOS("27.0"), .iOS("27.0")],  // Core AI
    products: [
        .library(name: "MossKit", targets: ["MossKit"]),
        .executable(name: "mossbench", targets: ["mossbench"]),
    ],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.32.3")],
    targets: [
        .target(name: "MossKit", dependencies: [.product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift")], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "mossbench", dependencies: ["MossKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
