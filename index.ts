import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { z } from 'zod';
import {
  StateGraph,        // Class untuk membuat graph workflow
  MessagesAnnotation, // Annotation untuk mengelola pesan dalam state
  START,             // Node awal dari graph
  END,               // Node akhir dari graph
  Annotation,        // Class untuk membuat custom annotation
} from '@langchain/langgraph';
import { BaseMessage, HumanMessage, AIMessage } from '@langchain/core/messages';

// ===== 1. Definisi State / Annotation =====

// Kita gunakan MessagesAnnotation yang asli
type State = typeof MessagesAnnotation.State & {
  message_type?: string;
  next?: string;
};

// Zod schema untuk output classifier node
const MessageClassifierSchema = z.object({
  message_type: z.enum(['emotional', 'logical']),
});

// ===== 2. Inisialisasi LLM =====

const llm = new ChatOpenAI({
  model: 'gpt-4o-mini',
  temperature: 0.7,
});

// ===== 3. LangGraph Node Functions =====

async function classifyNode(state: State): Promise<Partial<State>> {
  const msgs = state.messages;
  const last = msgs[msgs.length - 1];
  
  const prompt = [
    {
      role: 'system',
      content: `Classify the user message as either:
- 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems
- 'logical': if it asks for facts, information, logical analysis, or practical solutions.
Return only 'emotional' or 'logical'.`,
    },
    { role: 'user', content: last.content },
  ];
  
  const result = await llm.invoke(prompt);
  const txt = typeof result.content === 'string' ? result.content : result.content.toString();
  const message_type: 'emotional' | 'logical' =
    txt.toLowerCase().includes('emotional') ? 'emotional' : 'logical';
  
  return { message_type };
}

function routerNode(state: State): Partial<State> {
  const message_type = state.message_type ?? 'logical';
  if (message_type === 'emotional') {
    return { next: 'therapist' };
  }
  return { next: 'logical' };
}

async function therapistNode(state: State): Promise<Partial<State>> {
  const msgs = state.messages;
  const userMsg = msgs.find((msg: BaseMessage) => msg instanceof HumanMessage);
  if (!userMsg) return state;
  
  const prompt = [
    {
      role: 'system',
      content: `You are a compassionate therapist. Focus on emotional aspects. Show empathy, validate feelings, help process emotions.`,
    },
    { role: 'user', content: userMsg.content },
  ];
  
  const reply = await llm.invoke(prompt);
  return { messages: [reply] };
}

async function logicalNode(state: State): Promise<Partial<State>> {
  const msgs = state.messages;
  const userMsg = msgs.find((msg: BaseMessage) => msg instanceof HumanMessage);
  if (!userMsg) return state;
  
  const prompt = [
    {
      role: 'system',
      content: `You are a purely logical assistant. Focus only on facts and information. Provide clear, concise answers.`,
    },
    { role: 'user', content: userMsg.content },
  ];
  
  const reply = await llm.invoke(prompt);
  return { messages: [reply] };
}

// ===== 4. Build LangGraph dengan StateGraph =====

function buildGraph() {
  const graph = new StateGraph(MessagesAnnotation);

  // Add nodes (seperti Python add_node)
  graph.addNode('classifier', classifyNode);
  graph.addNode('router', routerNode);
  graph.addNode('therapist', therapistNode);
  graph.addNode('logical', logicalNode);

  // Add edges dengan workaround untuk tipe issues
  // Menggunakan any untuk mengatasi masalah tipe LangGraph TypeScript
  (graph as any).addEdge(START, 'classifier');
  (graph as any).addEdge('classifier', 'router');

  // Add conditional edges (seperti Python add_conditional_edges)
  (graph as any).addConditionalEdges(
    'router',
    (state: State) => state.next || 'logical',
    {
      therapist: 'therapist',
      logical: 'logical',
    }
  );

  (graph as any).addEdge('therapist', END);
  (graph as any).addEdge('logical', END);

  return graph.compile();
}

// ===== 5. Chat Loop =====

async function runChatbot() {
  const graph = buildGraph();

  console.log('LangGraph Chatbot with StateGraph started! Type your message or "exit" to quit.');

  const rl = require('readline').createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  for await (const line of rl) {
    const user_input = line.trim();
    
    if (user_input.toLowerCase() === 'exit') {
      console.log('Bye!');
      rl.close();
      break;
    }

    if (!user_input) continue;

    try {
      // Create state with user message
      const state: State = {
        messages: [new HumanMessage(user_input)],
        message_type: undefined,
        next: undefined
      } as State;

      // Run through LangGraph
      const result = await graph.invoke(state);

      // Display results
      console.log(`\n[Classification: ${(result as any).message_type}]`);
      
      // Show response
      const lastMsg = result.messages[result.messages.length - 1];
      if (lastMsg instanceof AIMessage) {
        const content = typeof lastMsg.content === 'string' 
          ? lastMsg.content 
          : String(lastMsg.content);
        const label = (result as any).message_type === 'emotional' ? 'Therapist Response' : 'Logical Response';
        console.log(`\n${label}: ${content}`);
      }

    } catch (error) {
      console.error('Error:', error);
    }

    process.stdout.write('\nUser: ');
  }
}

// ===== 6. Entry Point =====
if (require.main === module) {
  process.stdout.write('User: ');
  runChatbot().catch((e) => {
    console.error('Error in chatbot:', e);
    process.exit(1);
  });
}