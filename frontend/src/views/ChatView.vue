<template>
  <section class="page page-chat">
    <div class="page-heading"><div><h1>对话工作台</h1><p>让每个客户问题，找到合适的解答。</p></div><button class="quiet-button" :disabled="busy" @click="clearConversation"><AppIcon name="plus" />新建会话</button></div>
    <div class="chat-layout">
      <section class="chat-stage" aria-label="客服对话">
        <div class="stage-bar"><span class="stage-context"><span :class="['status-dot', healthOk ? 'online' : 'offline']"></span>智能客服</span><span>{{ messages.length ? `${messages.length} 条消息` : '等待开始对话' }}</span></div>
        <div ref="messageList" class="messages" role="log" aria-label="对话记录" aria-live="polite" :aria-busy="busy">
          <div v-if="!messages.length" class="empty-state">
            <div class="conversation-mark"><AppIcon name="shop" /><span><AppIcon name="chat" /></span></div>
            <span class="welcome-label">你好，这里是 ShopMind</span><h2>今天，有什么可以帮你？</h2><p>订单、物流、退款或技术问题，从这里开始。</p>
            <div class="starter-prompts"><button v-for="prompt in prompts" :key="prompt.label" @click="usePrompt(prompt.text)"><AppIcon :name="prompt.icon" /><span><strong>{{ prompt.label }}</strong><small>{{ prompt.description }}</small></span><AppIcon name="arrow" /></button></div>
          </div>
          <article v-for="item in messages" :key="item.id" :class="['message', item.role]">
            <div class="message-meta"><span>{{ item.role === 'user' ? '你' : 'ShopMind' }}</span><small v-if="item.meta">{{ item.meta }}</small></div><p>{{ item.content }}</p>
            <details v-if="item.trace" class="message-trace"><summary>工具调用 <span v-if="item.trace.toolsUsed?.length">{{ item.trace.toolsUsed.length }}</span></summary><div v-if="item.trace.toolCalls?.length" class="trace-calls"><details v-for="(call, index) in item.trace.toolCalls" :key="`${item.id}-${index}`"><summary><strong>{{ call.tool_name }}</strong><span :class="call.success ? 'success' : 'danger'">{{ call.success ? '成功' : '失败' }}</span></summary><pre>{{ formatJson(call.input || {}) }}</pre></details></div><p v-else class="side-empty">没有可展示的工具输入。</p></details>
          </article>
          <div v-if="busy" class="thinking" role="status"><span class="status-dot online"></span>正在处理你的问题…</div>
        </div>
        <form class="composer" @submit.prevent="sendMessage"><label class="sr-only" for="chat-message">消息</label><textarea id="chat-message" v-model="draft" rows="2" placeholder="输入你的问题，例如：退款审核通过了，多久到账？" @keydown="handleSendShortcut"></textarea><div class="composer-bottom"><span>Ctrl / ⌘ + Enter 发送</span><button type="submit" :disabled="busy || !draft.trim()">{{ busy ? '处理中' : '发送' }}<AppIcon name="send" /></button></div></form>
      </section>
      <aside ref="sidebarRef" class="chat-sidebar" aria-label="会话信息与运行状态">
        <div class="chat-sidebar-scroll">
          <section class="side-card session-card">
            <div class="card-heading"><h2>当前会话</h2><span class="badge neutral">{{ settings.conversationId ? '进行中' : '新会话' }}</span></div>
            <div class="session-grid"><div><span>用户</span><strong>{{ settings.userId || 'anonymous' }}</strong></div><div><span>会话 ID</span><strong :title="settings.conversationId">{{ settings.conversationId || '发送消息后生成' }}</strong></div></div>
            <details class="connection-settings"><summary><AppIcon name="settings" />会话设置</summary><div class="form-stack"><label><span>用户 ID</span><input v-model="settings.userId" @change="persist" placeholder="u1001" /></label><label><span>会话 ID</span><input v-model="settings.conversationId" @change="persist" placeholder="自动生成" /></label><div class="side-actions"><button class="quiet-button" @click="checkHealth">检查连接</button><button class="quiet-button" @click="refreshConsole">刷新状态</button></div><span :class="healthOk ? 'success' : 'muted'">{{ healthOk ? '连接正常' : healthLabel }}</span></div></details>
          </section>
          <section class="side-card trace-card">
            <div class="card-heading"><h2>本轮处理</h2><AppIcon name="monitor" /></div>
            <div v-if="lastResponse" class="trace-body"><div class="latency"><span>响应耗时</span><strong>{{ lastResponse.latencyMs || '—' }}<small> ms</small></strong></div><dl class="detail-list"><div><dt>主 Agent</dt><dd>{{ lastResponse.primaryAgent || lastResponse.agentType || '—' }}</dd></div><div><dt>识别意图</dt><dd>{{ lastResponse.intent || '—' }}</dd></div><div><dt>路由置信度</dt><dd>{{ formatPercent(lastResponse.routingConfidence) }}</dd></div><div><dt>知识库</dt><dd>{{ lastResponse.knowledgeUsed ? '已使用' : '未使用' }}</dd></div><div><dt>人工升级</dt><dd>{{ lastResponse.escalated ? '需要交接' : '无需升级' }}</dd></div></dl><p v-if="lastResponse.routingReason" class="routing-reason">{{ lastResponse.routingReason }}</p><details v-if="lastTrace?.trace" class="trace-details"><summary>查看调用轨迹</summary><pre>{{ formatJson(lastTrace.trace) }}</pre></details></div>
            <div v-else class="trace-placeholder"><AppIcon name="monitor" /><p>发送消息后查看处理过程</p><small>意图识别、Agent 路由与耗时</small></div>
          </section>
          <RuntimeSummary />
          <p class="sidebar-footnote"><AppIcon name="shield" />回复仅提供咨询与处理指引。</p>
        </div>
      </aside>
    </div>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import RuntimeSummary from '../components/RuntimeSummary.vue'
import AppIcon from '../components/AppIcon.vue'
const { settings, messages, draft, busy, healthOk, healthLabel, messageList, sidebarRef, lastResponse, lastTrace, persist, refreshConsole, checkHealth, sendMessage, usePrompt, clearConversation, formatPercent, formatJson } = toRefs(inject('shopmind-console'))
const prompts = [
  { label: '退款与售后', description: '申请条件与到账时效', icon: 'receipt', text: '退款审核通过后一般多久到账？' },
  { label: '物流配送', description: '配送时效与物流异常', icon: 'truck', text: '快递显示签收了，但我没收到怎么办？' },
  { label: '订单与发票', description: '订单状态与发票规则', icon: 'document', text: '发票多久可以开具？' },
  { label: '技术支持', description: '登录问题与故障排查', icon: 'tool', text: '登录时提示错误，应该怎么排查？' },
]
function handleSendShortcut(event) {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault()
    sendMessage.value()
  }
}
</script>
