declare module "node:test" {
  export default function test(
    name: string,
    fn: () => void | Promise<void>
  ): void;
  export { test };
}

declare module "node:assert/strict" {
  export function equal<T>(
    actual: T,
    expected: T,
    message?: string | Error
  ): void;
  export function deepEqual<T>(
    actual: T,
    expected: T,
    message?: string | Error
  ): void;
  export function match(
    value: string,
    regExp: RegExp,
    message?: string | Error
  ): void;
  export function doesNotMatch(
    value: string,
    regExp: RegExp,
    message?: string | Error
  ): void;
  export function ok(value: unknown, message?: string | Error): asserts value;
  const assert: {
    equal: typeof equal;
    deepEqual: typeof deepEqual;
    match: typeof match;
    doesNotMatch: typeof doesNotMatch;
    ok: typeof ok;
  };
  export default assert;
}
