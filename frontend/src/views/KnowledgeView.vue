<template>
  <section class="page page-knowledge">
    <div class="page-heading"><div><h1>知识库</h1><p>让每一次回答，都有可靠的业务依据。</p></div><div class="count-display" title="知识文档切分后存入知识库的片段总数"><AppIcon name="book" /><strong>{{ knowledgeCount }}</strong><span>知识片段</span></div></div>
    <div class="knowledge-layout">
      <section class="workspace-card search-workspace">
        <div class="card-heading"><div><h2>检索知识</h2><p>输入客户问题，查找相关业务规则。</p></div><AppIcon name="search" /></div>
        <form class="search-line" @submit.prevent="searchKnowledge"><label class="sr-only" for="knowledge-query">检索问题</label><div class="search-input"><AppIcon name="search" /><input id="knowledge-query" v-model="searchQuery" placeholder="例如：退款多久到账" /></div><button :disabled="busy || !searchQuery.trim()">{{ busy ? '检索中' : '搜索' }}</button></form>
        <div v-if="searchResults.length" class="result-list" aria-live="polite">
          <div class="results-caption">找到 {{ searchResults.length }} 个相关片段</div>
          <article v-for="(item, index) in searchResults" :key="item.chunk_id || item.id || index" class="result-item"><div class="result-title"><span class="document-symbol"><AppIcon name="document" /></span><div><h3>{{ item.title || '未命名文档' }}</h3><span v-if="item.section" class="result-section">{{ item.section }}</span></div><small :title="item.rrf_score != null ? '多路检索融合分，不代表概率' : '检索相关性分数'">{{ item.rrf_score != null ? '融合分' : '检索分' }} {{ item.score ?? '—' }}</small></div><p>{{ item.content }}</p></article>
        </div>
        <div v-else class="workspace-empty"><AppIcon name="book" /><h3>知识，随问随查</h3><p>输入一个具体问题，查看知识库中的相关片段。</p></div>
      </section>
      <section class="workspace-card import-workspace">
        <div class="card-heading"><div><h2>添加知识</h2><p>补充客服规范、政策与处理流程。</p></div><AppIcon name="plus" /></div>
        <div class="form-stack"><label><span>标题</span><input v-model="docTitle" placeholder="例如：退款补充政策" /></label><label><span>内容</span><textarea v-model="docContent" rows="8" placeholder="输入业务规则或处理流程"></textarea></label><button @click="submitKnowledge" :disabled="busy || !docTitle.trim() || !docContent.trim()"><AppIcon name="plus" />添加文档</button></div>
        <div class="upload-zone"><AppIcon name="upload" /><strong>已有知识文件？</strong><p>支持 TXT、Markdown 和 JSON，最大 10 MB。</p><label class="upload-button">选择文件<input type="file" accept=".txt,.md,.json" :disabled="busy" @change="handleUpload" /></label></div>
      </section>
    </div>
  </section>
</template>
<script setup>
import { inject, toRefs } from 'vue'
import AppIcon from '../components/AppIcon.vue'
const { busy, knowledgeCount, searchQuery, searchResults, docTitle, docContent, searchKnowledge, submitKnowledge, handleUpload } = toRefs(inject('shopmind-console'))
</script>
