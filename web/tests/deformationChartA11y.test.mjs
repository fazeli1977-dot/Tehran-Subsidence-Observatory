import assert from "node:assert/strict";
import test from "node:test";
import { deformationChartAriaLabel } from "../src/components/deformationChartA11y.ts";

test("uses a Persian accessible name for Persian charts", () => {
  assert.equal(
    deformationChartAriaLabel("fa"),
    "سری زمانی جابه‌جایی در راستای خط دید (LOS)",
  );
});

test("keeps the English accessible name for English charts", () => {
  assert.equal(deformationChartAriaLabel("en"), "LOS displacement time series");
});
