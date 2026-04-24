"""
Aes — Linguagem de Programação para Inteligência Artificial
Versão 4.1 — Q&A Interativo

Novidades v4.1:
  - answers nome { "Resposta 1", "Resposta 2", ... }  → tabela de respostas indexadas
  - ask rede with answers tabela                       → loop interativo no terminal
  - encode(texto, perguntas) builtin                   → vetor one-hot por similaridade
  - argmax(lista) builtin                              → índice do maior valor

Novidades v4.0:
  - Controle de fluxo: if/else, repeat
  - Funções definidas pelo usuário: func nome(params) { }
  - Booleanos e comparadores: true, false, ==, !=, >, <, >=, <=
  - Operadores lógicos: and, or, not
  - Strings operáveis: concatenação com +
  - Funções matemáticas embutidas: sqrt, log, abs, pow, sin, cos, exp
  - Operações em listas: sum, mean, dot, len, map
  - Potência: **
  - Backpropagation real no train (SGD com MSE)
  - Ativações reais por camada: relu, sigmoid, tanh, linear
  - Métricas de treino: loss exibido por época
  - save / load modelo
  - input do usuário
  - Mensagens de erro com linha e coluna
  - REPL interativo
  - Importar outros arquivos .aes
"""

import re
import math
import random
import json
import sys
import os

# ============================================================
# ERROS CUSTOMIZADOS
# ============================================================

class AesError(Exception):
    def __init__(self, msg, line=None, col=None):
        loc = f" [linha {line}, col {col}]" if line else ""
        super().__init__(f"[Aes] {msg}{loc}")

class AesSyntaxError(AesError): pass
class AesRuntimeError(AesError): pass
class AesNameError(AesError): pass
class AesTypeError(AesError): pass

# ============================================================
# LEXER
# ============================================================

TOKEN_TYPES = [
    ('NUMBER',   r'\d+(\.\d+)?'),
    ('STRING',   r'"[^"]*"'),

    # Palavras-chave — ordem importa (antes de IDENT)
    ('FUNC',     r'\bfunc\b'),
    ('RETURN',   r'\breturn\b'),
    ('IF',       r'\bif\b'),
    ('ELSE',     r'\belse\b'),
    ('REPEAT',   r'\brepeat\b'),
    ('TIMES',    r'\btimes\b'),
    ('TRUE',     r'\btrue\b'),
    ('FALSE',    r'\bfalse\b'),
    ('AND',      r'\band\b'),
    ('OR',       r'\bor\b'),
    ('NOT',      r'\bnot\b'),
    ('LET',      r'\blet\b'),
    ('PRINT',    r'\bprint\b'),
    ('INPUT',    r'\binput\b'),
    ('IMPORT',   r'\bimport\b'),
    ('NETWORK',  r'\bnetwork\b'),
    ('LAYER',    r'\blayer\b'),
    ('TRAIN',    r'\btrain\b'),
    ('PREDICT',  r'\bpredict\b'),
    ('ANSWERS',  r'\banswers\b'),
    ('ASK',      r'\bask\b'),
    ('SAVE',     r'\bsave\b'),
    ('LOAD',     r'\bload\b'),
    ('WITH',     r'\bwith\b'),
    ('NEURONS',  r'\bneurons\b'),
    ('EPOCHS',   r'\bepochs\b'),
    ('RATE',     r'\brate\b'),
    ('OUTPUT',   r'\boutput\b'),
    ('ACTIVATE', r'\bactivate\b'),
    ('RELU',     r'\brelu\b'),
    ('SIGMOID',  r'\bsigmoid\b'),
    ('TANH',     r'\btanh\b'),
    ('LINEAR',   r'\blinear\b'),

    # Operadores duplos antes dos simples
    ('POW',      r'\*\*'),
    ('GTE',      r'>='),
    ('LTE',      r'<='),
    ('EQ',       r'=='),
    ('NEQ',      r'!='),
    ('GT',       r'>'),
    ('LT',       r'<'),
    ('PLUS',     r'\+'),
    ('MINUS',    r'-'),
    ('MULT',     r'\*'),
    ('DIV',      r'/'),
    ('MOD',      r'%'),

    ('LBRACE',   r'\{'),
    ('RBRACE',   r'\}'),
    ('LBRACKET', r'\['),
    ('RBRACKET', r'\]'),
    ('LPAREN',   r'\('),
    ('RPAREN',   r'\)'),
    ('COMMA',    r','),
    ('ASSIGN',   r'='),

    ('SKIP',     r'[ \t]+'),
    ('COMMENT',  r'#[^\n]*'),
    ('NEWLINE',  r'\n'),

    ('IDENT',    r'[a-zA-Z_][a-zA-Z0-9_]*'),
]

_COMPILED = [(t, re.compile(p)) for t, p in TOKEN_TYPES]

def tokenize(code):
    tokens = []
    pos = 0
    line = 1
    line_start = 0

    while pos < len(code):
        matched = False
        for ttype, regex in _COMPILED:
            m = regex.match(code, pos)
            if m:
                value = m.group(0)
                col = pos - line_start + 1
                if ttype == 'NEWLINE':
                    line += 1
                    line_start = m.end()
                elif ttype not in ('SKIP', 'COMMENT'):
                    tokens.append((ttype, value, line, col))
                pos = m.end()
                matched = True
                break

        if not matched:
            col = pos - line_start + 1
            raise AesSyntaxError(f"Caractere inválido: '{code[pos]}'", line, col)

    return tokens

# ============================================================
# PARSER
# ============================================================

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset=0):
        i = self.pos + offset
        if i < len(self.tokens):
            return self.tokens[i]
        return (None, None, None, None)

    def consume(self, expected=None):
        if self.pos >= len(self.tokens):
            raise AesSyntaxError("Fim inesperado do código")
        ttype, value, line, col = self.tokens[self.pos]
        if expected and ttype != expected:
            raise AesSyntaxError(f"Esperado '{expected}', encontrado '{ttype}' ('{value}')", line, col)
        self.pos += 1
        return value

    def pos_info(self):
        t = self.peek()
        return t[2], t[3]

    def parse(self):
        body = []
        while self.pos < len(self.tokens):
            stmt = self.parse_statement()
            if stmt:
                body.append(stmt)
        return {'type': 'Program', 'body': body}

    def parse_block(self):
        self.consume('LBRACE')
        body = []
        while self.peek()[0] != 'RBRACE':
            stmt = self.parse_statement()
            if stmt:
                body.append(stmt)
        self.consume('RBRACE')
        return body

    def parse_statement(self):
        ttype = self.peek()[0]
        line, col = self.pos_info()

        if ttype == 'LET':     return self.parse_let(line, col)
        if ttype == 'PRINT':   return self.parse_print(line, col)
        if ttype == 'INPUT':   return self.parse_input_stmt(line, col)
        if ttype == 'IMPORT':  return self.parse_import(line, col)
        if ttype == 'IF':      return self.parse_if(line, col)
        if ttype == 'REPEAT':  return self.parse_repeat(line, col)
        if ttype == 'FUNC':    return self.parse_func(line, col)
        if ttype == 'RETURN':  return self.parse_return(line, col)
        if ttype == 'NETWORK': return self.parse_network(line, col)
        if ttype == 'TRAIN':   return self.parse_train(line, col)
        if ttype == 'PREDICT': return self.parse_predict(line, col)
        if ttype == 'ANSWERS': return self.parse_answers(line, col)
        if ttype == 'ASK':     return self.parse_ask(line, col)
        if ttype == 'SAVE':    return self.parse_save(line, col)
        if ttype == 'LOAD':    return self.parse_load(line, col)

        # Atribuição a variável existente: nome = expr
        if ttype == 'IDENT' and self.peek(1)[0] == 'ASSIGN':
            return self.parse_assign(line, col)

        # Chamada de função como statement: nome(args)
        if ttype == 'IDENT' and self.peek(1)[0] == 'LPAREN':
            expr = self.parse_expression()
            return {'type': 'ExprStmt', 'expr': expr, 'line': line}

        self.pos += 1
        return None

    # ---- Declarações ----

    def parse_let(self, line, col):
        self.consume('LET')
        name = self.consume('IDENT')
        self.consume('ASSIGN')
        value = self.parse_expression()
        return {'type': 'Let', 'name': name, 'value': value, 'line': line}

    def parse_assign(self, line, col):
        name = self.consume('IDENT')
        self.consume('ASSIGN')
        value = self.parse_expression()
        return {'type': 'Assign', 'name': name, 'value': value, 'line': line}

    def parse_print(self, line, col):
        self.consume('PRINT')
        return {'type': 'Print', 'value': self.parse_expression(), 'line': line}

    def parse_input_stmt(self, line, col):
        self.consume('INPUT')
        name = self.consume('IDENT')
        prompt = ""
        if self.peek()[0] == 'STRING':
            prompt = self.consume('STRING')[1:-1]
        return {'type': 'InputStmt', 'name': name, 'prompt': prompt, 'line': line}

    def parse_import(self, line, col):
        self.consume('IMPORT')
        path = self.consume('STRING')[1:-1]
        return {'type': 'Import', 'path': path, 'line': line}

    def parse_return(self, line, col):
        self.consume('RETURN')
        value = self.parse_expression()
        return {'type': 'Return', 'value': value, 'line': line}

    def parse_if(self, line, col):
        self.consume('IF')
        cond = self.parse_expression()
        then_block = self.parse_block()
        else_block = None
        if self.peek()[0] == 'ELSE':
            self.consume('ELSE')
            else_block = self.parse_block()
        return {'type': 'If', 'cond': cond, 'then': then_block, 'else': else_block, 'line': line}

    def parse_repeat(self, line, col):
        self.consume('REPEAT')
        count = self.parse_expression()
        self.consume('TIMES')
        body = self.parse_block()
        return {'type': 'Repeat', 'count': count, 'body': body, 'line': line}

    def parse_func(self, line, col):
        self.consume('FUNC')
        name = self.consume('IDENT')
        self.consume('LPAREN')
        params = []
        while self.peek()[0] != 'RPAREN':
            params.append(self.consume('IDENT'))
            if self.peek()[0] == 'COMMA':
                self.consume('COMMA')
        self.consume('RPAREN')
        body = self.parse_block()
        return {'type': 'FuncDef', 'name': name, 'params': params, 'body': body, 'line': line}

    # ---- IA ----

    def parse_network(self, line, col):
        self.consume('NETWORK')
        name = self.consume('IDENT')
        self.consume('LBRACE')
        layers = []
        while self.peek()[0] != 'RBRACE':
            self.consume('LAYER')
            self.consume()          # ignora índice (1, 2, ...)
            self.consume('WITH')
            self.consume('NEURONS')
            n = self.parse_expression()
            act = 'sigmoid'
            if self.peek()[0] == 'ACTIVATE':
                self.consume('ACTIVATE')
                act = self.consume()  # relu / sigmoid / tanh / linear
            layers.append({'neurons': n, 'activation': act})
        self.consume('RBRACE')
        return {'type': 'Network', 'name': name, 'layers': layers, 'line': line}

    def parse_train(self, line, col):
        self.consume('TRAIN')
        name = self.consume('IDENT')
        self.consume('WITH')
        self.consume('INPUT')
        X = self.parse_list()
        self.consume('OUTPUT')
        Y = self.parse_list()
        epochs = 100
        rate = 0.01
        verbose = True
        if self.peek()[0] == 'EPOCHS':
            self.consume('EPOCHS')
            epochs = self.parse_expression()
        if self.peek()[0] == 'RATE':
            self.consume('RATE')
            rate = self.parse_expression()
        return {'type': 'Train', 'name': name, 'X': X, 'Y': Y,
                'epochs': epochs, 'rate': rate, 'verbose': verbose, 'line': line}

    def parse_predict(self, line, col):
        self.consume('PREDICT')
        name = self.consume('IDENT')
        self.consume('WITH')
        self.consume('INPUT')
        data = self.parse_list()
        return {'type': 'Predict', 'name': name, 'data': data, 'line': line}

    def parse_answers(self, line, col):
        self.consume('ANSWERS')
        name = self.consume('IDENT')
        self.consume('LBRACE')
        items = []
        while self.peek()[0] != 'RBRACE':
            ttype, value, ln, cl = self.peek()
            if ttype == 'STRING':
                self.consume('STRING')
                items.append(value[1:-1])
            elif ttype == 'COMMA':
                self.consume('COMMA')
            else:
                raise AesSyntaxError(f"Esperado string dentro de answers, encontrado '{value}'", ln, cl)
        self.consume('RBRACE')
        return {'type': 'Answers', 'name': name, 'items': items, 'line': line}

    def parse_ask(self, line, col):
        self.consume('ASK')
        net_name = self.consume('IDENT')
        self.consume('WITH')
        self.consume('ANSWERS')
        ans_name = self.consume('IDENT')
        # Opcional: questions tabela_de_perguntas
        questions_name = None
        if self.peek()[0] == 'IDENT' and self.peek()[1] == 'questions':
            self.consume('IDENT')  # "questions"
            questions_name = self.consume('IDENT')
        return {'type': 'Ask', 'net': net_name, 'answers': ans_name,
                'questions': questions_name, 'line': line}

    def parse_save(self, line, col):
        self.consume('SAVE')
        name = self.consume('IDENT')
        path = self.consume('STRING')[1:-1]
        return {'type': 'Save', 'name': name, 'path': path, 'line': line}

    def parse_load(self, line, col):
        self.consume('LOAD')
        name = self.consume('IDENT')
        path = self.consume('STRING')[1:-1]
        return {'type': 'Load', 'name': name, 'path': path, 'line': line}

    # ---- Expressões ----

    def parse_expression(self):
        return self.parse_or()

    def parse_or(self):
        node = self.parse_and()
        while self.peek()[0] == 'OR':
            self.consume('OR')
            right = self.parse_and()
            node = {'type': 'BinaryOp', 'op': 'or', 'left': node, 'right': right}
        return node

    def parse_and(self):
        node = self.parse_not()
        while self.peek()[0] == 'AND':
            self.consume('AND')
            right = self.parse_not()
            node = {'type': 'BinaryOp', 'op': 'and', 'left': node, 'right': right}
        return node

    def parse_not(self):
        if self.peek()[0] == 'NOT':
            self.consume('NOT')
            return {'type': 'UnaryOp', 'op': 'not', 'operand': self.parse_not()}
        return self.parse_comparison()

    def parse_comparison(self):
        node = self.parse_add()
        cmp_ops = ('EQ', 'NEQ', 'GT', 'LT', 'GTE', 'LTE')
        while self.peek()[0] in cmp_ops:
            op = self.consume()
            right = self.parse_add()
            node = {'type': 'BinaryOp', 'op': op, 'left': node, 'right': right}
        return node

    def parse_add(self):
        node = self.parse_term()
        while self.peek()[0] in ('PLUS', 'MINUS'):
            op = self.consume()
            right = self.parse_term()
            node = {'type': 'BinaryOp', 'op': op, 'left': node, 'right': right}
        return node

    def parse_term(self):
        node = self.parse_power()
        while self.peek()[0] in ('MULT', 'DIV', 'MOD'):
            op = self.consume()
            right = self.parse_power()
            node = {'type': 'BinaryOp', 'op': op, 'left': node, 'right': right}
        return node

    def parse_power(self):
        node = self.parse_unary()
        if self.peek()[0] == 'POW':
            self.consume('POW')
            exp = self.parse_power()   # direita-associativo
            node = {'type': 'BinaryOp', 'op': '**', 'left': node, 'right': exp}
        return node

    def parse_unary(self):
        if self.peek()[0] == 'MINUS':
            self.consume('MINUS')
            return {'type': 'UnaryOp', 'op': '-', 'operand': self.parse_unary()}
        return self.parse_call()

    def parse_call(self):
        """Trata chamadas de função e funções embutidas: nome(args)"""
        ttype, value, line, col = self.peek()

        if ttype == 'IDENT' and self.peek(1)[0] == 'LPAREN':
            self.consume('IDENT')
            self.consume('LPAREN')
            args = []
            while self.peek()[0] != 'RPAREN':
                args.append(self.parse_expression())
                if self.peek()[0] == 'COMMA':
                    self.consume('COMMA')
            self.consume('RPAREN')
            return {'type': 'Call', 'name': value, 'args': args, 'line': line}

        return self.parse_factor()

    def parse_factor(self):
        ttype, value, line, col = self.peek()

        if ttype == 'NUMBER':
            self.consume()
            return float(value)

        if ttype == 'STRING':
            self.consume()
            return {'type': 'String', 'value': value[1:-1]}

        if ttype == 'TRUE':
            self.consume()
            return True

        if ttype == 'FALSE':
            self.consume()
            return False

        if ttype == 'IDENT':
            self.consume()
            return {'type': 'VarRef', 'name': value, 'line': line}

        if ttype == 'LPAREN':
            self.consume('LPAREN')
            expr = self.parse_expression()
            self.consume('RPAREN')
            return expr

        if ttype == 'LBRACKET':
            return self.parse_list()

        raise AesSyntaxError(f"Expressão inválida: '{value}' ({ttype})", line, col)

    def parse_list(self):
        line, col = self.pos_info()
        self.consume('LBRACKET')
        items = []
        while self.peek()[0] != 'RBRACKET':
            items.append(self.parse_expression())
            if self.peek()[0] == 'COMMA':
                self.consume('COMMA')
        self.consume('RBRACKET')
        return {'type': 'List', 'items': items, 'line': line}

# ============================================================
# REDE NEURAL COM BACKPROPAGATION REAL
# ============================================================

def _act(name, x):
    if name == 'sigmoid': return 1 / (1 + math.exp(-max(-500, min(500, x))))
    if name == 'relu':    return max(0.0, x)
    if name == 'tanh':    return math.tanh(x)
    if name == 'linear':  return x
    return x

def _act_d(name, a):
    """Derivada da ativação em função da saída já ativada."""
    if name == 'sigmoid': return a * (1 - a)
    if name == 'relu':    return 1.0 if a > 0 else 0.0
    if name == 'tanh':    return 1 - a * a
    if name == 'linear':  return 1.0
    return 1.0

class NeuralNetwork:
    def __init__(self, layer_configs):
        """layer_configs: lista de {'neurons': n, 'activation': str}"""
        self.configs = layer_configs
        sizes = [int(c['neurons']) for c in layer_configs]
        acts  = [c['activation'] for c in layer_configs]

        self.weights = []
        self.biases  = []
        self.acts    = acts[1:]  # ativação de cada camada (exceto input)

        for i in range(len(sizes) - 1):
            fan_in = sizes[i]
            fan_out = sizes[i + 1]
            # Xavier init
            limit = math.sqrt(6 / (fan_in + fan_out))
            W = [[random.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)]
            b = [0.0] * fan_out
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, x):
        """Retorna (saída_final, lista_de_ativações_por_camada)"""
        activations = [x]
        cur = x
        for W, b, act in zip(self.weights, self.biases, self.acts):
            nxt = []
            for j in range(len(W)):
                z = sum(W[j][k] * cur[k] for k in range(len(cur))) + b[j]
                nxt.append(_act(act, z))
            cur = nxt
            activations.append(cur)
        return cur, activations

    def train_step(self, x, y_true, lr):
        """SGD com backpropagation. Retorna loss (MSE)."""
        # Forward
        _, activations = self.forward(x)

        # Loss MSE
        out = activations[-1]
        loss = sum((o - t) ** 2 for o, t in zip(out, y_true)) / len(y_true)

        # Backprop — delta da camada de saída
        deltas = []
        delta = [(out[j] - y_true[j]) * _act_d(self.acts[-1], out[j]) for j in range(len(out))]
        deltas.insert(0, delta)

        # Propagar erro para camadas anteriores
        for i in range(len(self.weights) - 2, -1, -1):
            W = self.weights[i + 1]
            act = self.acts[i]
            a_i = activations[i + 1]
            new_delta = []
            for k in range(len(a_i)):
                err = sum(W[j][k] * deltas[0][j] for j in range(len(W)))
                new_delta.append(err * _act_d(act, a_i[k]))
            deltas.insert(0, new_delta)

        # Atualizar pesos
        for i, (W, b, delta) in enumerate(zip(self.weights, self.biases, deltas)):
            a_prev = activations[i]
            for j in range(len(W)):
                for k in range(len(a_prev)):
                    W[j][k] -= lr * delta[j] * a_prev[k]
                b[j] -= lr * delta[j]

        return loss

    def to_dict(self):
        return {
            'configs': self.configs,
            'weights': self.weights,
            'biases':  self.biases,
        }

    @classmethod
    def from_dict(cls, d):
        nn = cls(d['configs'])
        nn.weights = d['weights']
        nn.biases  = d['biases']
        return nn

def _tokenize_text(text):
    """Divide texto em palavras normalizadas."""
    return set(re.sub(r'[^a-zA-ZÀ-ú0-9]', ' ', text.lower()).split())

def _similarity(text_a, text_b):
    """Similaridade de Jaccard entre dois textos."""
    a = _tokenize_text(text_a)
    b = _tokenize_text(text_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def _encode_text(texto, perguntas):
    """
    Dado um texto digitado pelo usuário e uma lista de perguntas conhecidas,
    retorna um vetor de similaridades (soft one-hot).
    """
    sims = [_similarity(texto, str(p)) for p in perguntas]
    total = sum(sims)
    if total == 0:
        # Nenhuma similaridade: distribui igual
        n = len(perguntas)
        return [1.0 / n] * n
    return [s / total for s in sims]


# ============================================================
# CLASSE DE RETORNO (para funções)
# ============================================================

class ReturnValue(Exception):
    def __init__(self, value):
        self.value = value

# ============================================================
# INTERPRETADOR
# ============================================================

BUILTINS_MATH = {
    'sqrt': lambda args: math.sqrt(args[0]),
    'log':  lambda args: math.log(args[0]) if len(args) == 1 else math.log(args[0], args[1]),
    'abs':  lambda args: abs(args[0]),
    'pow':  lambda args: args[0] ** args[1],
    'sin':  lambda args: math.sin(args[0]),
    'cos':  lambda args: math.cos(args[0]),
    'exp':  lambda args: math.exp(args[0]),
    'floor':lambda args: float(math.floor(args[0])),
    'ceil': lambda args: float(math.ceil(args[0])),
    'round':lambda args: float(round(args[0])),
    'rand': lambda args: random.random(),
    # Operações em listas
    'sum':  lambda args: sum(args[0]),
    'mean': lambda args: sum(args[0]) / len(args[0]),
    'len':  lambda args: float(len(args[0])),
    'dot':  lambda args: sum(a * b for a, b in zip(args[0], args[1])),
    'max':  lambda args: max(args[0]) if isinstance(args[0], list) else max(args),
    'min':  lambda args: min(args[0]) if isinstance(args[0], list) else min(args),
    'map':  lambda args: [args[0](env, [x]) for x in args[1]],  # tratado especialmente
    # argmax: índice do maior valor numa lista
    'argmax': lambda args: float(args[0].index(max(args[0]))),
    # encode: converte texto para vetor one-hot por similaridade com lista de perguntas
    'encode': lambda args: _encode_text(str(args[0]), args[1]),
}

class Interpreter:
    def __init__(self, env=None):
        self.env_stack = [env or {}]   # pilha de escopos
        self.networks  = {}
        self.functions = {}
        self.answers_tables = {}       # tabelas de respostas para Q&A

    @property
    def env(self):
        return self.env_stack[-1]

    def push_scope(self, bindings=None):
        new = dict(self.env)            # herda escopo pai
        if bindings:
            new.update(bindings)
        self.env_stack.append(new)

    def pop_scope(self):
        self.env_stack.pop()

    def resolve(self, val, line=None):
        if val is None or isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return val

        if isinstance(val, dict):
            t = val.get('type')

            if t == 'String':
                return val['value']

            if t == 'List':
                return [self.resolve(i, line) for i in val['items']]

            if t == 'VarRef':
                name = val['name']
                if name in self.env:
                    return self.env[name]
                raise AesNameError(f"Variável '{name}' não definida", val.get('line'), None)

            if t == 'BinaryOp':
                return self.eval_binop(val)

            if t == 'UnaryOp':
                return self.eval_unary(val)

            if t == 'Call':
                return self.call_function(val['name'], val['args'], val.get('line'))

        if isinstance(val, list):
            return [self.resolve(v, line) for v in val]

        return val

    def eval_binop(self, node):
        op = node['op']
        # Curto-circuito lógico
        if op == 'and':
            return self.resolve(node['left']) and self.resolve(node['right'])
        if op == 'or':
            return self.resolve(node['left']) or self.resolve(node['right'])

        l = self.resolve(node['left'])
        r = self.resolve(node['right'])

        if op == '+':
            if isinstance(l, str) or isinstance(r, str):
                return str(l) + str(r)
            return l + r
        if op == '-':  return l - r
        if op == '*':  return l * r
        if op == '/':
            if r == 0: raise AesRuntimeError("Divisão por zero")
            return l / r
        if op == '%':  return l % r
        if op == '**': return l ** r
        if op == '==': return l == r
        if op == '!=': return l != r
        if op == '>':  return l > r
        if op == '<':  return l < r
        if op == '>=': return l >= r
        if op == '<=': return l <= r

        raise AesRuntimeError(f"Operador desconhecido: '{op}'")

    def eval_unary(self, node):
        op = node['op']
        v = self.resolve(node['operand'])
        if op == '-':   return -v
        if op == 'not': return not v
        raise AesRuntimeError(f"Operador unário desconhecido: '{op}'")

    def call_function(self, name, arg_nodes, line=None):
        args = [self.resolve(a) for a in arg_nodes]

        # Funções embutidas matemáticas
        if name in BUILTINS_MATH:
            try:
                return BUILTINS_MATH[name](args)
            except Exception as e:
                raise AesRuntimeError(f"Erro em '{name}': {e}", line)

        # Funções definidas pelo usuário
        if name in self.functions:
            fn = self.functions[name]
            if len(args) != len(fn['params']):
                raise AesRuntimeError(
                    f"Função '{name}' espera {len(fn['params'])} argumento(s), recebeu {len(args)}", line)
            bindings = dict(zip(fn['params'], args))
            self.push_scope(bindings)
            result = None
            try:
                for stmt in fn['body']:
                    self.exec(stmt)
            except ReturnValue as rv:
                result = rv.value
            finally:
                self.pop_scope()
            return result

        raise AesNameError(f"Função '{name}' não definida", line)

    # ---- Executor de statements ----

    def run(self, ast):
        for node in ast['body']:
            self.exec(node)

    def exec(self, node):
        t = node['type']

        if t == 'Let':
            self.env[node['name']] = self.resolve(node['value'], node.get('line'))

        elif t == 'Assign':
            if node['name'] not in self.env:
                raise AesNameError(f"Variável '{node['name']}' não foi declarada com 'let'", node.get('line'))
            self.env[node['name']] = self.resolve(node['value'], node.get('line'))

        elif t == 'Print':
            v = self.resolve(node['value'], node.get('line'))
            print(self._format(v))

        elif t == 'InputStmt':
            prompt = node['prompt'] + " " if node['prompt'] else ""
            raw = input(prompt)
            try:
                val = float(raw)
            except ValueError:
                val = raw
            self.env[node['name']] = val

        elif t == 'Import':
            path = node['path']
            if not os.path.exists(path):
                raise AesRuntimeError(f"Arquivo não encontrado: '{path}'", node.get('line'))
            run_file(path, self)

        elif t == 'ExprStmt':
            self.resolve(node['expr'])

        elif t == 'Return':
            raise ReturnValue(self.resolve(node['value'], node.get('line')))

        elif t == 'FuncDef':
            self.functions[node['name']] = {
                'params': node['params'],
                'body':   node['body'],
            }

        elif t == 'If':
            cond = self.resolve(node['cond'], node.get('line'))
            if cond:
                for stmt in node['then']:
                    self.exec(stmt)
            elif node['else']:
                for stmt in node['else']:
                    self.exec(stmt)

        elif t == 'Repeat':
            count = int(self.resolve(node['count'], node.get('line')))
            for _ in range(count):
                for stmt in node['body']:
                    self.exec(stmt)

        elif t == 'Network':
            layers = []
            for lc in node['layers']:
                n = int(self.resolve(lc['neurons']))
                layers.append({'neurons': n, 'activation': lc['activation']})
            self.networks[node['name']] = NeuralNetwork(layers)
            sizes = [l['neurons'] for l in layers]
            acts  = [l['activation'] for l in layers]
            print(f"Rede '{node['name']}' criada — camadas: {sizes} | ativações: {acts}")

        elif t == 'Train':
            nn = self._get_network(node['name'], node.get('line'))
            X = self.resolve(node['X'])
            Y = self.resolve(node['Y'])
            epochs = int(self.resolve(node['epochs']))
            rate   = float(self.resolve(node['rate']))

            # X e Y podem ser listas simples (1 sample) ou lista de listas
            if not isinstance(X[0], list):
                X = [X]
                Y = [Y]

            print(f"\nTreinando '{node['name']}' — {epochs} épocas | lr={rate}")
            print("-" * 40)
            log_every = max(1, epochs // 10)

            for epoch in range(1, epochs + 1):
                total_loss = 0.0
                # Embaralha amostras a cada época
                pairs = list(zip(X, Y))
                random.shuffle(pairs)
                for x_i, y_i in pairs:
                    total_loss += nn.train_step(x_i, y_i, rate)
                avg_loss = total_loss / len(X)
                if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
                    bar = self._loss_bar(avg_loss)
                    print(f"  época {epoch:>5d}/{epochs}  loss={avg_loss:.6f}  {bar}")

            print("-" * 40)
            print("Treino concluído.\n")

        elif t == 'Predict':
            nn = self._get_network(node['name'], node.get('line'))
            data = self.resolve(node['data'])
            if not isinstance(data[0], list):
                data = [data]
            for sample in data:
                out, _ = nn.forward(sample)
                fmt = [f"{v:.4f}" for v in out]
                print(f"Predição: {fmt}")

        elif t == 'Answers':
            self.answers_tables[node['name']] = node['items']
            print(f"Tabela '{node['name']}' — {len(node['items'])} resposta(s) registrada(s)")

        elif t == 'Ask':
            nn  = self._get_network(node['net'], node.get('line'))
            ans = self.answers_tables.get(node['answers'])
            if ans is None:
                raise AesNameError(f"Tabela de respostas '{node['answers']}' não definida", node.get('line'))

            # Perguntas conhecidas (para encode) — opcionais
            known_qs = self.answers_tables.get(node['questions']) if node['questions'] else None

            print("\n" + "="*44)
            print("  IA de Q&A — Aes v4.1")
            print("  Digite 'sair' para encerrar")
            print("="*44 + "\n")

            while True:
                try:
                    pergunta = input("Você: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nEncerrando.")
                    break

                if pergunta.lower() in ('sair', 'exit', 'quit', ''):
                    print("Até logo!")
                    break

                # Codifica a pergunta em vetor
                if known_qs:
                    vec = _encode_text(pergunta, known_qs)
                else:
                    # Sem perguntas de referência: usa one-hot do tamanho da entrada da rede
                    n_in = len(nn.weights[0][0])
                    vec = _encode_text(pergunta, [str(i) for i in range(n_in)])

                # Forward pass
                out, _ = nn.forward(vec)

                # Pega o índice com maior probabilidade
                idx = out.index(max(out))
                confianca = max(out)

                if idx < len(ans):
                    resposta = ans[idx]
                    conf_str = f"({confianca*100:.0f}% confiança)"
                    print(f"IA: {resposta} {conf_str}\n")
                else:
                    print("IA: Não sei responder isso.\n")

        elif t == 'Save':
            nn = self._get_network(node['name'], node.get('line'))
            with open(node['path'], 'w') as f:
                json.dump(nn.to_dict(), f, indent=2)
            print(f"Modelo '{node['name']}' salvo em '{node['path']}'")

        elif t == 'Load':
            with open(node['path'], 'r') as f:
                d = json.load(f)
            self.networks[node['name']] = NeuralNetwork.from_dict(d)
            print(f"Modelo '{node['name']}' carregado de '{node['path']}'")

    # ---- Helpers ----

    def _get_network(self, name, line):
        if name not in self.networks:
            raise AesNameError(f"Rede neural '{name}' não definida", line)
        return self.networks[name]

    def _format(self, v):
        if isinstance(v, bool): return "true" if v else "false"
        if isinstance(v, float) and v == int(v): return str(int(v))
        if isinstance(v, list): return "[" + ", ".join(self._format(x) for x in v) + "]"
        return str(v)

    def _loss_bar(self, loss, width=20):
        filled = max(0, min(width, int((1 - min(loss, 1.0)) * width)))
        return "[" + "=" * filled + " " * (width - filled) + f"] {loss*100:.2f}%"

# ============================================================
# FUNÇÕES DE EXECUÇÃO
# ============================================================

def run_code(code, interpreter=None):
    tokens = tokenize(code)
    ast = Parser(tokens).parse()
    interp = interpreter or Interpreter()
    interp.run(ast)
    return interp

def run_file(path, interpreter=None):
    with open(path, 'r', encoding='utf-8') as f:
        code = f.read()
    return run_code(code, interpreter)

# ============================================================
# REPL INTERATIVO
# ============================================================

REPL_BANNER = """
╔══════════════════════════════════════════╗
║   Aes Language  v4.0  —  REPL           ║
║   Digite 'sair' para encerrar           ║
╚══════════════════════════════════════════╝
"""

def repl():
    print(REPL_BANNER)
    interp = Interpreter()
    while True:
        try:
            line = input("aes> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté logo!")
            break

        if line in ('sair', 'exit', 'quit'):
            print("Até logo!")
            break
        if not line:
            continue

        try:
            run_code(line, interp)
        except AesError as e:
            print(f"  Erro: {e}")
        except Exception as e:
            print(f"  Erro interno: {e}")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':
    if len(sys.argv) == 1:
        repl()
    elif sys.argv[1] == '--repl':
        repl()
    else:
        try:
            run_file(sys.argv[1])
        except AesError as e:
            print(f"\nErro: {e}", file=sys.stderr)
            sys.exit(1)
        except FileNotFoundError:
            print(f"Arquivo não encontrado: {sys.argv[1]}", file=sys.stderr)
            sys.exit(1)