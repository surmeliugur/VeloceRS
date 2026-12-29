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
const testEntry = join(root, "tests", "model_manager.test.tsx");
const outFile = join(tmpdir(), `velocers-ui-test-${process.pid}.cjs`);

try {
  execFileSync(
    esbuildBin,
    [
      testEntry,
      "--bundle",
      "--platform=node",
      "--format=cjs",
      "--jsx=automatic",
      "--external:node:*",
      `--outfile=${outFile}`,
    ],
    { cwd: root, env, stdio: "inherit" }
  );

  execFileSync(process.execPath, ["--test", outFile], {
    cwd: root,
    env,
    stdio: "inherit",
  });
} finally {
  if (existsSync(outFile)) {
    unlinkSync(outFile);
  }
}
