<template>
  <section class="page page-skills">
    <div class="page-heading"><div><h1>业务能力</h1><p>把处理规范交给合适的 Agent，让回复保持一致。</p></div><button class="quiet-button" :disabled="busy" @click="reloadSkillSet"><AppIcon name="refresh" />重新加载</button></div>
    <div class="section-intro"><span class="badge brand">{{ skillsData.count ?? skillsData.skills.length }} 项已加载</span><span>根据 Agent 类型与消息关键词按需启用</span></div>
    <div class="skills-grid">
      <article v-for="skill in skillsData.skills" :key="skill.name" class="workspace-card skill-card">
        <div class="card-heading"><span class="skill-symbol"><AppIcon :name="skillIcon(skill)" /></span><span :class="['badge', skill.enabled === false ? 'neutral' : 'positive']">{{ skill.enabled === false ? '已停用' : '可用' }}</span></div>
        <h2>{{ skill.name }}</h2><p>{{ skill.description || '为对应业务提供处理规则与回复边界。' }}</p>
        <div class="skill-tags"><span v-for="agent in skill.agents || []" :key="agent" class="badge neutral">{{ agentLabels[agent] || agent }}</span><span v-if="!skill.agents?.length" class="badge neutral">所有 Agent</span></div>
        <div class="skill-footer"><AppIcon name="document" /><span>业务规范</span><small>{{ skill.content_chars || 0 }} 字符</small></div>
      </article>
    </div>
    <div v-if="!skillsData.skills.length" class="workspace-card workspace-empty"><AppIcon name="skills" /><h3>还没有加载业务能力</h3><p>在 Skills 目录添加业务规范后，点击重新加载。</p></div>
    <div v-if="skillsData.errors?.length" class="inline-error" role="alert"><p v-for="error in skillsData.errors" :key="error">{{ error }}</p></div>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import AppIcon from '../components/AppIcon.vue'
const { skillsData, reloadSkillSet, busy } = toRefs(inject('shopmind-console'))
const agentLabels = { general: '通用客服', technical: '技术支持', billing: '账单退款', logistics: '物流服务', escalation: '人工交接' }
function skillIcon(skill) {
  return ({ technical: 'tool', billing: 'receipt', logistics: 'truck', general: 'chat', escalation: 'shield' })[skill.agents?.[0]] || 'skills'
}
</script>
