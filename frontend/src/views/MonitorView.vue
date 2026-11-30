<template>
  <section class="page page-monitor">
    <div class="page-heading"><div><h1>运行监控</h1><p>关注服务表现，及时发现需要处理的问题。</p></div><button class="quiet-button" @click="loadMonitor"><AppIcon name="refresh" />刷新</button></div>
    <RuntimeSummary />
    <section class="workspace-card table-panel"><div class="card-heading"><div><h2>Agent 表现</h2><p>当前服务进程中的实例调用统计</p></div><span class="badge neutral">{{ Object.keys(monitorData.agent_stats || {}).length }} 个实例</span></div><div class="table-scroll" tabindex="0" aria-label="Agent 表现表格"><table><thead><tr><th scope="col">Agent</th><th scope="col">调用次数</th><th scope="col">成功率</th><th scope="col">平均耗时</th><th scope="col">路由评分</th><th scope="col">路由状态</th></tr></thead><tbody><tr v-for="(stats, key) in monitorData.agent_stats" :key="key"><td><span class="agent-name">{{ agentName(key) }}</span><small class="table-secondary">{{ key }}</small></td><td>{{ stats.total }}</td><td>{{ stats.total ? formatPercent(stats.success_rate) : '—' }}</td><td>{{ stats.total ? `${Math.round(stats.avg_ms || 0).toLocaleString()} ms` : '—' }}</td><td>{{ Number(stats.routing_score ?? 0).toFixed(2) }}</td><td><span :class="['badge', stats.monitor_penalty > 0 ? 'caution' : 'positive']">{{ stats.monitor_penalty > 0 ? '已降权' : '正常' }}</span></td></tr><tr v-if="!Object.keys(monitorData.agent_stats || {}).length"><td colspan="6" class="table-empty">暂无实例统计，请检查服务连接。</td></tr></tbody></table></div></section>
    <section v-if="monitorData.suggestions?.length" class="workspace-card"><div class="card-heading"><h2>运行建议</h2></div><div class="recommendations"><article v-for="item in monitorData.suggestions" :key="item.title"><h3>{{ item.title }}</h3><p>{{ item.action }}</p></article></div></section>
    <details class="raw-details"><summary>查看原始监控数据</summary><pre>{{ formatJson(monitorData) }}</pre></details>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import RuntimeSummary from '../components/RuntimeSummary.vue'
import AppIcon from '../components/AppIcon.vue'
const { monitorData, loadMonitor, formatJson, formatPercent } = toRefs(inject('shopmind-console'))
const names = { general: '通用客服', technical: '技术支持', billing: '账单与退款', logistics: '物流服务', escalation: '人工交接' }
function agentName(key) { return names[key.replace(/_\d+$/, '')] || key }
</script>
