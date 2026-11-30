<template>
  <section class="page page-evaluation">
    <div class="page-heading"><div><h1>效果评测</h1><p>用同一套问题，持续验证 Agent 的回答质量。</p></div><button @click="runEvaluation" :disabled="busy"><AppIcon name="evaluate" />{{ busy ? '评测中…' : '运行评测' }}</button></div>
    <div class="evaluation-editor-layout">
      <section class="workspace-card evaluation-input"><div class="card-heading"><div><h2>评测用例</h2><p>粘贴 JSON，或从文件导入。</p></div><label class="upload-button"><AppIcon name="upload" />导入 JSON<input type="file" accept=".json,application/json" :disabled="busy" @change="importEvaluation" /></label></div><label><span class="sr-only">评测用例 JSON</span><textarea v-model="evaluationInput" rows="9" spellcheck="false" placeholder="输入包含 intent_cases 或 dialog_cases 的 JSON 对象" :aria-invalid="!!evaluationError" :aria-describedby="evaluationError ? 'evaluation-error' : undefined"></textarea></label><p v-if="evaluationError" id="evaluation-error" class="evaluation-error" role="alert">{{ evaluationError }}</p></section>
      <aside class="evaluation-guide"><span class="guide-icon"><AppIcon name="evaluate" /></span><h2>先验证，再优化</h2><p>支持意图识别和单轮、多轮对话评测。报告包含评分、通过率与回归结果。</p><details><summary>查看用例格式</summary><pre>{{ example }}</pre></details></aside>
    </div>
    <div v-if="evalData" class="evaluation-content">
      <div class="evaluation-summary"><div class="score-hero"><span>通过率</span><strong>{{ formatPercent(evalData.pass_rate) }}</strong><small>{{ evalData.passed }} / {{ evalData.total }} 条用例通过</small></div><div><span>通过用例</span><strong>{{ evalData.passed }}</strong></div><div><span>评测总数</span><strong>{{ evalData.total }}</strong></div><div><span>回归项</span><strong :class="evalData.regressions?.length ? 'danger' : 'success'">{{ evalData.regressions?.length || 0 }}</strong></div></div>
      <div class="evaluation-layout"><section class="workspace-card"><div class="card-heading"><h2>平均评分</h2><span class="muted">0—1</span></div><div class="score-list"><div v-for="(value, key) in evalData.avg_scores" :key="key"><span>{{ scoreNames[key] || key }}</span><meter min="0" max="1" :value="Number(value)" :aria-label="scoreNames[key] || key"></meter><strong>{{ Number(value).toFixed(2) }}</strong></div></div></section><section class="workspace-card"><div class="card-heading"><h2>优化建议</h2><AppIcon name="tool" /></div><div v-if="evalData.recommendations?.length" class="recommendations"><p v-for="(item, index) in evalData.recommendations" :key="index">{{ item }}</p></div><p v-else class="side-empty">本次评测没有返回额外建议。</p><div v-if="evalData.regressions?.length" class="regression-list"><h3>需要关注的回归</h3><p v-for="item in evalData.regressions" :key="item">{{ item }}</p></div></section></div>
    </div>
    <div v-else class="evaluation-empty"><AppIcon name="evaluate" /><h2>评测结果将在这里呈现</h2><p>导入用例后，点击右上角运行评测。</p></div>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import AppIcon from '../components/AppIcon.vue'
const { busy, evalData, evaluationInput, evaluationError, runEvaluation, importEvaluation, formatPercent } = toRefs(inject('shopmind-console'))
const scoreNames = { relevance: '相关性', accuracy: '准确性', completeness: '完整性', helpfulness: '有用性', intent_accuracy: '意图准确率' }
const example = JSON.stringify({ dialog_cases: [{ question: '退款审核通过后多久到账？' }, { turns: ['快递没收到', '显示签收了'] }] }, null, 2)
</script>
