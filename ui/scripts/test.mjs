import { execFileSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  readdirSync,
  unlinkSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const env = { ...process.env };

function resolveEsbuildBinary() {
  if (env.ESBUILD_BINARY_PATH && existsSync(env.ESBUILD_BINARY_PATH)) {
    return env.ESBUILD_BINARY_PATH;
  }
  const pnpmDir = join(root, "node_modules", ".pnpm");
  if (existsSync(pnpmDir)) {
    const entry = readdirSync(pnpmDir).find((d) =>
      d.startsWith("@esbuild+linux-x64@")
    );
    if (entry) {
      const candidate = join(
        pnpmDir,
        entry,
        "node_modules",
        "@esbuild",
        "linux-x64",
        "bin",
        "esbuild"
      );
      if (existsSync(candidate)) {
        // On noexec NTFS/FUSE mounts, copy esbuild to /tmp so it can execute.
        const tmpBin = join(tmpdir(), "velocers-esbuild");
        copyFileSync(candidate, tmpBin);
        chmodSync(tmpBin, 0o755);
        env.ESBUILD_BINARY_PATH = tmpBin;
        return tmpBin;
      }
    }
  }
  return "esbuild";
}

const esbuildBin = resolveEsbuildBinary();
const testsDir = join(root, "tests");

execFileSync(
  process.execPath,
  [
    join(root, "node_modules", "typescript", "bin", "tsc"),
    "-p",
    join(root, "tsconfig.test.json"),
    "--noEmit",
  ],
  { cwd: root, env, stdio: "inherit" }
);

const testFiles = readdirSync(testsDir)
  .filter((f) => f.endsWith(".test.tsx"))
  .sort();

const outFiles = [];
try {
  for (const file of testFiles) {
    const entry = join(testsDir, file);
    const outFile = join(
      tmpdir(),
      `velocers-ui-test-${process.pid}-${file.replace(/\W+/g, "_")}.mjs`
    );
    execFileSync(
      esbuildBin,
      [
        entry,
        "--bundle",
        "--platform=node",
        "--format=esm",
        "--jsx=automatic",
        "--external:node:*",
        '--banner:js=import { createRequire as __velocersCreateRequire } from "node:module"; const require = __velocersCreateRequire(import.meta.url);',
        `--outfile=${outFile}`,
      ],
      { cwd: root, env, stdio: "inherit" }
    );
    outFiles.push(outFile);
  }

  execFileSync(process.execPath, ["--test", ...outFiles], {
    cwd: root,
    env,
    stdio: "inherit",
  });
} finally {
  for (const f of outFiles) {
    if (existsSync(f)) {
      unlinkSync(f);
    }
  }
}
