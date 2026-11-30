<template>
  <section class="side-card monitor-card">
    <div class="card-heading"><h2>运行状态</h2><button class="icon-button" aria-label="刷新运行状态" @click="loadMonitor"><AppIcon name="refresh" /></button></div>
    <div class="mini-stats"><div><strong>{{ totalRequests }}</strong><span>Agent 调用</span></div><div><strong>{{ agentCount }}</strong><span>Agent 实例</span></div><div title="最多显示 10 条按指标与对象去重的未解除告警"><strong :class="{ 'warning-text': activeAlerts.length }">{{ activeAlerts.length }}</strong><span>活跃告警</span></div></div>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import AppIcon from './AppIcon.vue'
const { activeAlerts, agentCount, totalRequests, loadMonitor } = toRefs(inject('shopmind-console'))
</script>
