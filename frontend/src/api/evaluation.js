export function parseEvaluationInput(text) {
  let body
  try {
    body = JSON.parse(text)
  } catch {
    throw new Error('请提供格式正确的评测 JSON。')
  }
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    throw new Error('评测 JSON 必须是包含 intent_cases 或 dialog_cases 的对象。')
  }
  let count = 0
  for (const key of ['intent_cases', 'dialog_cases']) {
    if (body[key] == null) continue
    if (!Array.isArray(body[key])) throw new Error(`${key} 必须是数组。`)
    for (const [index, item] of body[key].entries()) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        throw new Error(`${key} 第 ${index + 1} 条必须是对象。`)
      }
      if (key === 'intent_cases') {
        if (!isText(item.message) || !isText(item.expected_intent)) {
          throw new Error(`意图用例第 ${index + 1} 条需要非空 message 和 expected_intent。`)
        }
      } else if (item.turns != null) {
        if (!Array.isArray(item.turns) || !item.turns.length || !item.turns.every(isText)) {
          throw new Error(`对话用例第 ${index + 1} 条的 turns 必须包含非空字符串。`)
        }
      } else if (!isText(item.question)) {
        throw new Error(`对话用例第 ${index + 1} 条需要非空 question 或 turns。`)
      }
      count += 1
    }
  }
  if (!count) throw new Error('至少提供一条意图或对话评测用例。')
  return body
}

function isText(value) {
  return typeof value === 'string' && value.trim().length > 0
}
