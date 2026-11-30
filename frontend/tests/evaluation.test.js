import test from 'node:test'
import assert from 'node:assert/strict'
import { parseEvaluationInput } from '../src/api/evaluation.js'

test('accepts user supplied single-turn, multi-turn and intent cases', () => {
  const body = {
    intent_cases: [{ message: 'unit input', expected_intent: 'query' }],
    dialog_cases: [{ question: 'unit input' }, { turns: ['first', 'second'] }]
  }
  assert.deepEqual(parseEvaluationInput(JSON.stringify(body)), body)
})

test('rejects malformed, empty and invalid cases before submission', () => {
  for (const body of ['', '{}', '[]', '{"dialog_cases":[]}',
    '{"dialog_cases":[{"turns":[" "]}]}',
    '{"intent_cases":[{"message":"x"}]}']) {
    assert.throws(() => parseEvaluationInput(body))
  }
})
