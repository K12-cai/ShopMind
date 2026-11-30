<template>
  <div :class="['app-shell', `app-shell-${activeView}`]">
    <a class="skip-link" href="#workspace">跳到工作区</a>
    <aside class="app-navigation">
      <a class="brand" href="#chat" aria-label="ShopMind 首页" @click.prevent="activeView = 'chat'">
        <span class="brand-mark"><AppIcon name="shop" /></span>
        <span class="brand-copy"><strong>ShopMind</strong><small>电商服务工作台</small></span>
      </a>
      <span class="nav-caption">工作空间</span>
      <nav class="view-nav" aria-label="工作区">
        <button v-for="view in views" :key="view.id" :class="{ active: activeView === view.id }" :aria-current="activeView === view.id ? 'page' : undefined" @click="activeView = view.id">
          <AppIcon :name="view.icon" /><span>{{ view.label }}</span><span v-if="activeView === view.id" class="nav-active-mark"></span>
        </button>
      </nav>
      <div class="nav-bottom">
        <a class="nav-docs" :href="docsUrl" target="_blank" rel="noreferrer"><AppIcon name="document" /><span>API 文档</span><AppIcon name="external" /></a>
        <div class="nav-service"><span :class="['status-dot', healthOk ? 'online' : 'offline']"></span><span>{{ healthOk ? '服务已连接' : '服务未连接' }}</span></div>
      </div>
    </aside>
    <div class="app-main">
      <header class="topbar">
        <div class="breadcrumb"><span>工作空间</span><AppIcon name="chevron" /><strong>{{ pageName }}</strong></div>
        <div class="topbar-tools"><span class="environment-pill"><i :class="['status-dot', healthOk ? 'online' : 'offline']"></i>{{ healthOk ? '系统在线' : '连接待检查' }}</span><span class="avatar" :title="`当前用户：${settings.userId}`">{{ userInitial }}</span></div>
      </header>
      <main id="workspace" tabindex="-1">
        <ChatView v-if="activeView === 'chat'" />
        <KnowledgeView v-else-if="activeView === 'knowledge'" />
        <SkillsView v-else-if="activeView === 'skills'" />
        <MonitorView v-else-if="activeView === 'monitor'" />
        <EvaluationView v-else />
      </main>
    </div>
    <div v-if="toast" class="toast" role="status"><AppIcon name="check" />{{ toast }}</div>
  </div>
</template>
<script setup>
import { computed, provide, reactive, toRefs } from 'vue'
import { useConsole } from './composables/useConsole'
import AppIcon from './components/AppIcon.vue'
import ChatView from './views/ChatView.vue'
import KnowledgeView from './views/KnowledgeView.vue'
import SkillsView from './views/SkillsView.vue'
import MonitorView from './views/MonitorView.vue'
import EvaluationView from './views/EvaluationView.vue'
const state = reactive(useConsole())
provide('shopmind-console', state)
const { activeView, toast, healthOk, docsUrl, userInitial, settings } = toRefs(state)
const views = [
  { id: 'chat', label: '对话', icon: 'chat' },
  { id: 'knowledge', label: '知识库', icon: 'book' },
  { id: 'evaluation', label: '评测', icon: 'evaluate' },
  { id: 'skills', label: 'Skills', icon: 'skills' },
  { id: 'monitor', label: '监控', icon: 'monitor' },
]
const pageName = computed(() => views.find(view => view.id === activeView.value)?.label)
</script>
