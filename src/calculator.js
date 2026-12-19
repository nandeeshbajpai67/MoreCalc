/**
 * Calculus — Precision Scientific Calculator PWA
 * Pure ES6+ Vanilla JavaScript engine:
 *  - Custom Lexer (unary vs binary minus, implicit multiplication, scientific E notation)
 *  - Shunting-yard Infix-to-RPN parser (strict BODMAS precedence, zero eval())
 *  - Arbitrary-precision BigNumber evaluator via math.js (CODATA 2022 constants)
 *  - Numerical Differentiation (O(h^4) Richardson Extrapolation on central difference)
 *  - Numerical Integration (Adaptive Simpson's 1/3 Rule, tol = 1e-10, max depth = 15)
 *  - Responsive History (localStorage), System/Manual Theme, Haptics, & Offline PWA
 */

// Exact CODATA 2022 high-precision constants
const CODATA_PI = '3.1415926535897932384626433832795028841971693993751058209749445923';
const CODATA_E = '2.7182818284590452353602874713526624977572470936999595749669676277';

const STORAGE_KEYS = {
  HISTORY: 'calculus_history_v1',
  SETTINGS: 'calculus_settings_v1',
  MEMORY: 'calculus_memory_v1',
};

const MAX_HISTORY_ITEMS = 100;
const SIMPSON_TOLERANCE = 1e-10;
const SIMPSON_MAX_DEPTH = 15;

// ============================================================================
// 1. Math.js BigNumber Engine Initialization (Local + CDN Fallback)
// ============================================================================

let mathBN = null;

function ensureMathEngine() {
  if (mathBN) return mathBN;
  if (typeof window.math === 'undefined') {
    throw new Error('Math engine is still loading. Please try again.');
  }
  mathBN = window.math.create(window.math.all, {
    number: 'BigNumber',
    precision: 64,
  });
  return mathBN;
}

async function loadMathFallbackIfNeeded() {
  if (typeof window.math !== 'undefined') {
    ensureMathEngine();
    return;
  }
  await new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = 'https://cdn.jsdelivr.net/npm/mathjs@15.2.0/lib/browser/math.js';
    script.onload = resolve;
    script.onerror = () => reject(new Error('Failed to load math.js engine.'));
    document.head.appendChild(script);
  });
  ensureMathEngine();
}

// ============================================================================
// 2. Lexer / Tokenizer (Unary vs Binary Minus, Implicit Multiplication)
// ============================================================================

const FUNCTIONS = new Set([
  'sin',
  'cos',
  'tan',
  'asin',
  'acos',
  'atan',
  'sinh',
  'cosh',
  'tanh',
  'log',
  'ln',
  'sqrt',
  'cbrt',
  'yroot',
  'nthroot',
  'abs',
  'deriv',
  'integ',
]);

const CONSTANTS = new Set(['pi', 'e', 'ans']);

class CalcSyntaxError extends Error {
  constructor(message) {
    super(message);
    this.name = 'CalcSyntaxError';
  }
}

class CalcDomainError extends Error {
  constructor(message) {
    super(message);
    this.name = 'CalcDomainError';
  }
}

function normalizeExpressionText(raw) {
  return String(raw || '')
    .replace(/\u2212/g, '-') // Unicode minus −
    .replace(/\u00d7/g, '*') // Unicode multiply ×
    .replace(/\u00f7/g, '/') // Unicode divide ÷
    .replace(/\u03c0/g, 'pi') // π
    .replace(/\u221a/g, 'sqrt') // √
    .replace(/\u221b/g, 'cbrt'); // ∛
}

function isOperandStartChar(ch) {
  if (!ch) return false;
  return /[0-9.(a-zA-Z_]/.test(ch);
}

function tokenize(rawInput) {
  const input = normalizeExpressionText(rawInput).trim();
  if (!input) return [];

  const tokens = [];
  let i = 0;
  let expectOperand = true;

  const pushImplicitMulIfNeeded = () => {
    const prev = tokens[tokens.length - 1];
    if (!prev) return;
    if (
      prev.type === 'NUMBER' ||
      prev.type === 'CONST' ||
      prev.type === 'VAR' ||
      prev.type === 'RPAREN' ||
      prev.type === 'POSTFIX'
    ) {
      tokens.push({ type: 'BINARY', value: '*' });
    }
  };

  while (i < input.length) {
    const ch = input[i];

    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }

    // Number literal (supports decimals and scientific E notation like 1.25E-4)
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(input[i + 1] || ''))) {
      const slice = input.slice(i);
      const match = slice.match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/);
      if (!match) {
        throw new CalcSyntaxError(`Invalid number near "${slice.slice(0, 8)}"`);
      }
      pushImplicitMulIfNeeded();
      tokens.push({ type: 'NUMBER', value: match[0] });
      i += match[0].length;
      expectOperand = false;
      continue;
    }

    // Identifier: function, constant, or variable x
    if (/[a-zA-Z_]/.test(ch)) {
      const slice = input.slice(i);
      const match = slice.match(/^[a-zA-Z_][a-zA-Z0-9_]*/);
      const rawName = match[0];
      const lower = rawName.toLowerCase();

      if (FUNCTIONS.has(lower)) {
        pushImplicitMulIfNeeded();
        tokens.push({ type: 'FUNC', value: lower });
        i += rawName.length;
        expectOperand = true;
        continue;
      }

      if (CONSTANTS.has(lower)) {
        pushImplicitMulIfNeeded();
        tokens.push({ type: 'CONST', value: lower });
        i += rawName.length;
        expectOperand = false;
        continue;
      }

      if (lower === 'x') {
        pushImplicitMulIfNeeded();
        tokens.push({ type: 'VAR', value: 'x' });
        i += rawName.length;
        expectOperand = false;
        continue;
      }

      throw new CalcSyntaxError(`Unknown symbol "${rawName}"`);
    }

    // Parentheses and commas
    if (ch === '(') {
      const prev = tokens[tokens.length - 1];
      if (!prev || prev.type !== 'FUNC') {
        pushImplicitMulIfNeeded();
      }
      tokens.push({ type: 'LPAREN', value: '(' });
      i += 1;
      expectOperand = true;
      continue;
    }

    if (ch === ')') {
      tokens.push({ type: 'RPAREN', value: ')' });
      i += 1;
      expectOperand = false;
      continue;
    }

    if (ch === ',') {
      tokens.push({ type: 'COMMA', value: ',' });
      i += 1;
      expectOperand = true;
      continue;
    }

    // Unary vs Binary + / -
    if (ch === '+' || ch === '-') {
      if (expectOperand) {
        tokens.push({ type: 'UNARY', value: ch === '-' ? 'u-' : 'u+' });
      } else {
        tokens.push({ type: 'BINARY', value: ch });
      }
      i += 1;
      expectOperand = true;
      continue;
    }

    // Binary arithmetic operators
    if (ch === '*' || ch === '/' || ch === '^') {
      if (expectOperand) {
        throw new CalcSyntaxError(`Unexpected operator "${ch}"`);
      }
      tokens.push({ type: 'BINARY', value: ch });
      i += 1;
      expectOperand = true;
      continue;
    }

    // % can be binary modulo (e.g. 10 % 3) or postfix percent (e.g. 50%)
    if (ch === '%') {
      if (expectOperand) {
        throw new CalcSyntaxError('Unexpected "%" operator');
      }
      let nextIdx = i + 1;
      while (nextIdx < input.length && /\s/.test(input[nextIdx])) {
        nextIdx += 1;
      }
      const nextChar = input[nextIdx];
      if (isOperandStartChar(nextChar)) {
        tokens.push({ type: 'BINARY', value: 'mod' });
        expectOperand = true;
      } else {
        tokens.push({ type: 'POSTFIX', value: '%' });
        expectOperand = false;
      }
      i += 1;
      continue;
    }

    // Postfix factorial !
    if (ch === '!') {
      if (expectOperand) {
        throw new CalcSyntaxError('Unexpected "!" factorial operator');
      }
      tokens.push({ type: 'POSTFIX', value: '!' });
      i += 1;
      expectOperand = false;
      continue;
    }

    throw new CalcSyntaxError(`Unsupported character "${ch}"`);
  }

  return tokens;
}

// ============================================================================
// 3. Shunting-Yard Parser (BODMAS Precedence -> RPN AST)
// ============================================================================

const OPERATORS = {
  '+': { prec: 1, assoc: 'left', arity: 2 },
  '-': { prec: 1, assoc: 'left', arity: 2 },
  '*': { prec: 2, assoc: 'left', arity: 2 },
  '/': { prec: 2, assoc: 'left', arity: 2 },
  mod: { prec: 2, assoc: 'left', arity: 2 },
  'u+': { prec: 3, assoc: 'right', arity: 1, prefix: true },
  'u-': { prec: 3, assoc: 'right', arity: 1, prefix: true },
  '^': { prec: 4, assoc: 'right', arity: 2 },
};

function extractCallArguments(tokens, openParenIndex) {
  if (!tokens[openParenIndex] || tokens[openParenIndex].type !== 'LPAREN') {
    throw new CalcSyntaxError('Expected "(" after function name');
  }
  const args = [];
  let current = [];
  let depth = 0;

  for (let i = openParenIndex + 1; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.type === 'LPAREN') {
      depth += 1;
      current.push(tok);
    } else if (tok.type === 'RPAREN') {
      if (depth === 0) {
        if (current.length > 0 || args.length > 0) {
          args.push(current);
        }
        return { args, endIndex: i };
      }
      depth -= 1;
      current.push(tok);
    } else if (tok.type === 'COMMA' && depth === 0) {
      args.push(current);
      current = [];
    } else {
      current.push(tok);
    }
  }

  throw new CalcSyntaxError('Unclosed parenthesis in calculus function');
}

function compileTokensToRPN(tokens) {
  if (!tokens || tokens.length === 0) {
    throw new CalcSyntaxError('Incomplete expression');
  }

  const output = [];
  const opStack = [];
  const funcArgCounts = [];

  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i];

    if (token.type === 'NUMBER' || token.type === 'CONST' || token.type === 'VAR') {
      output.push(token);
      continue;
    }

    // Intercept calculus meta-functions deriv(...) and integ(...) cleanly
    if (token.type === 'FUNC' && (token.value === 'deriv' || token.value === 'integ')) {
      const { args, endIndex } = extractCallArguments(tokens, i + 1);

      if (token.value === 'deriv') {
        let fnTokens;
        let x0Tokens;
        if (args.length === 2) {
          [fnTokens, x0Tokens] = args;
        } else if (args.length === 3) {
          if (args[1].length !== 1 || args[1][0].type !== 'VAR') {
            throw new CalcSyntaxError('2nd argument in deriv(f(x), x, x0) must be variable x');
          }
          [fnTokens, , x0Tokens] = args;
        } else {
          throw new CalcSyntaxError('deriv requires 2 arguments: deriv(f(x), x0)');
        }
        output.push({
          type: 'CALC_DERIV',
          fnRPN: compileTokensToRPN(fnTokens),
          x0RPN: compileTokensToRPN(x0Tokens),
        });
      } else {
        let fnTokens;
        let aTokens;
        let bTokens;
        if (args.length === 3) {
          [fnTokens, aTokens, bTokens] = args;
        } else if (args.length === 4) {
          if (args[1].length !== 1 || args[1][0].type !== 'VAR') {
            throw new CalcSyntaxError('2nd argument in integ(f(x), x, a, b) must be variable x');
          }
          [fnTokens, , aTokens, bTokens] = args;
        } else {
          throw new CalcSyntaxError('integ requires 3 arguments: integ(f(x), a, b)');
        }
        output.push({
          type: 'CALC_INTEG',
          fnRPN: compileTokensToRPN(fnTokens),
          aRPN: compileTokensToRPN(aTokens),
          bRPN: compileTokensToRPN(bTokens),
        });
      }

      i = endIndex;
      continue;
    }

    if (token.type === 'FUNC') {
      if (!tokens[i + 1] || tokens[i + 1].type !== 'LPAREN') {
        throw new CalcSyntaxError(`Expected "(" after "${token.value}"`);
      }
      opStack.push(token);
      funcArgCounts.push(1);
      continue;
    }

    if (token.type === 'LPAREN') {
      opStack.push(token);
      continue;
    }

    if (token.type === 'COMMA') {
      while (opStack.length > 0 && opStack[opStack.length - 1].type !== 'LPAREN') {
        output.push(opStack.pop());
      }
      if (opStack.length === 0) {
        throw new CalcSyntaxError('Misplaced comma in expression');
      }
      if (funcArgCounts.length > 0) {
        funcArgCounts[funcArgCounts.length - 1] += 1;
      }
      continue;
    }

    if (token.type === 'RPAREN') {
      while (opStack.length > 0 && opStack[opStack.length - 1].type !== 'LPAREN') {
        output.push(opStack.pop());
      }
      if (opStack.length === 0) {
        throw new CalcSyntaxError('Mismatched closing parenthesis ")"');
      }
      opStack.pop(); // Discard LPAREN

      if (opStack.length > 0 && opStack[opStack.length - 1].type === 'FUNC') {
        const fnToken = opStack.pop();
        const argc = funcArgCounts.pop() || 1;
        output.push({ type: 'FUNC_CALL', value: fnToken.value, argc });
      }
      continue;
    }

    if (token.type === 'POSTFIX') {
      // Highest precedence postfix operator: pop higher-or-equal postfix? Directly emit since left-postfix binds tightest
      output.push(token);
      continue;
    }

    if (token.type === 'UNARY') {
      // Prefix unary binds to its upcoming operand; push directly without popping lower/higher ops
      opStack.push(token);
      continue;
    }

    if (token.type === 'BINARY') {
      const o1 = OPERATORS[token.value];
      while (opStack.length > 0) {
        const top = opStack[opStack.length - 1];
        if (top.type !== 'BINARY' && top.type !== 'UNARY') break;
        const o2 = OPERATORS[top.value];
        if (
          (o1.assoc === 'left' && o1.prec <= o2.prec) ||
          (o1.assoc === 'right' && o1.prec < o2.prec)
        ) {
          output.push(opStack.pop());
        } else {
          break;
        }
      }
      opStack.push(token);
      continue;
    }
  }

  while (opStack.length > 0) {
    const top = opStack.pop();
    if (top.type === 'LPAREN' || top.type === 'RPAREN') {
      throw new CalcSyntaxError('Unclosed parenthesis "("');
    }
    output.push(top);
  }

  return output;
}

// ============================================================================
// 4. BigNumber RPN Evaluator & Numerical Calculus Algorithms
// ============================================================================

function getPiBN(m) {
  return m.bignumber(CODATA_PI);
}

function getEBN(m) {
  return m.bignumber(CODATA_E);
}

function toRadiansBN(m, angleBN, angleUnit) {
  if (angleUnit === 'RAD') return angleBN;
  return m.divide(m.multiply(angleBN, getPiBN(m)), m.bignumber(180));
}

function fromRadiansBN(m, radBN, angleUnit) {
  if (angleUnit === 'RAD') return radBN;
  return m.divide(m.multiply(radBN, m.bignumber(180)), getPiBN(m));
}

function assertRealFiniteBN(bn, contextMsg) {
  if (!bn || typeof bn.isFinite !== 'function' || !bn.isFinite() || bn.isNaN()) {
    throw new CalcDomainError(contextMsg || 'Result is undefined or non-finite');
  }
}

function computeFactorialBN(m, nBN) {
  if (!nBN.isInteger() || nBN.isNegative()) {
    throw new CalcDomainError('Factorial requires a non-negative integer');
  }
  const n = nBN.toNumber();
  if (!Number.isFinite(n) || n > 1000) {
    throw new CalcDomainError('Factorial input too large (maximum 1000)');
  }
  let acc = m.bignumber(1);
  for (let k = 2; k <= n; k += 1) {
    acc = m.multiply(acc, m.bignumber(k));
  }
  return acc;
}

function evaluateTrigBN(m, fnName, argBN, angleUnit) {
  if (angleUnit === 'DEG') {
    // Handle exact quadrant angles in DEG mode cleanly
    const mod360 = m.mod(m.mod(argBN, 360).plus(360), 360);
    if (fnName === 'sin') {
      if (mod360.eq(0) || mod360.eq(180)) return m.bignumber(0);
      if (mod360.eq(30) || mod360.eq(150)) return m.bignumber('0.5');
      if (mod360.eq(210) || mod360.eq(330)) return m.bignumber('-0.5');
      if (mod360.eq(90)) return m.bignumber(1);
      if (mod360.eq(270)) return m.bignumber(-1);
    } else if (fnName === 'cos') {
      if (mod360.eq(90) || mod360.eq(270)) return m.bignumber(0);
      if (mod360.eq(60) || mod360.eq(300)) return m.bignumber('0.5');
      if (mod360.eq(120) || mod360.eq(240)) return m.bignumber('-0.5');
      if (mod360.eq(0)) return m.bignumber(1);
      if (mod360.eq(180)) return m.bignumber(-1);
    } else if (fnName === 'tan') {
      if (mod360.eq(90) || mod360.eq(270)) {
        throw new CalcDomainError('Tangent is undefined at odd multiples of 90°');
      }
      if (mod360.eq(0) || mod360.eq(180)) return m.bignumber(0);
      if (mod360.eq(45) || mod360.eq(225)) return m.bignumber(1);
      if (mod360.eq(135) || mod360.eq(315)) return m.bignumber(-1);
    }
  }

  const rad = toRadiansBN(m, argBN, angleUnit);
  if (fnName === 'tan') {
    const cosVal = m.cos(rad);
    if (m.abs(cosVal).lt(m.bignumber('1e-50'))) {
      throw new CalcDomainError('Tangent is undefined (division by zero)');
    }
    return m.tan(rad);
  }
  return m[fnName](rad);
}

/**
 * Numerical Differentiation (d/dx)
 * Uses Richardson Extrapolation on central finite difference:
 *   D(h)   = (f(x0 + h) - f(x0 - h)) / (2h)
 *   D(h/2) = (f(x0 + h/2) - f(x0 - h/2)) / h
 *   R      = (4 * D(h/2) - D(h)) / 3     -> O(h^4) truncation error
 */
function numericalDerivativeBN(fnRPN, x0BN, context) {
  const m = ensureMathEngine();
  const absX0 = m.abs(x0BN);
  const scale = absX0.gt(1) ? absX0 : m.bignumber(1);
  // With 64-digit BigNumber, h = 1e-6 * max(1, |x0|) gives O(h^4) ~ 1e-24 with negligible roundoff
  const h = m.multiply(m.bignumber('1e-6'), scale);
  const hHalf = m.divide(h, 2);

  const evalAt = (xVal) =>
    evaluateRPN(fnRPN, {
      ...context,
      xVal,
    });

  const fPlusH = evalAt(m.add(x0BN, h));
  const fMinusH = evalAt(m.subtract(x0BN, h));
  const dH = m.divide(m.subtract(fPlusH, fMinusH), m.multiply(2, h));

  const fPlusHalf = evalAt(m.add(x0BN, hHalf));
  const fMinusHalf = evalAt(m.subtract(x0BN, hHalf));
  const dHalf = m.divide(m.subtract(fPlusHalf, fMinusHalf), h);

  const result = m.divide(m.subtract(m.multiply(4, dHalf), dH), 3);
  assertRealFiniteBN(result, 'Derivative did not converge to a finite real value');
  return result;
}

/**
 * Numerical Integration (∫)
 * Adaptive Simpson's 1/3 Rule with strict tolerance (1e-10) and recursion depth limit (15).
 */
function adaptiveSimpsonBN(fnRPN, aBN, bBN, context) {
  const m = ensureMathEngine();
  if (aBN.eq(bBN)) return m.bignumber(0);

  let sign = 1;
  let lo = aBN.toNumber();
  let hi = bBN.toNumber();

  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    throw new CalcDomainError('Integration bounds must be finite numbers');
  }

  if (lo > hi) {
    [lo, hi] = [hi, lo];
    sign = -1;
  }

  const evalFn = (xNum) => {
    const valBN = evaluateRPN(fnRPN, {
      ...context,
      xVal: m.bignumber(xNum),
    });
    const num = valBN.toNumber();
    if (!Number.isFinite(num)) {
      throw new CalcDomainError('Integrand is undefined or non-finite on the interval');
    }
    return num;
  };

  const simpsonStep = (a, b, fa, fm, fb) => ((b - a) / 6) * (fa + 4 * fm + fb);

  function recurse(a, b, tol, whole, fa, fm, fb, depth) {
    const mid = 0.5 * (a + b);
    const leftMid = 0.5 * (a + mid);
    const rightMid = 0.5 * (mid + b);

    const fLeftMid = evalFn(leftMid);
    const fRightMid = evalFn(rightMid);

    const leftSimpson = simpsonStep(a, mid, fa, fLeftMid, fm);
    const rightSimpson = simpsonStep(mid, b, fm, fRightMid, fb);
    const delta = leftSimpson + rightSimpson - whole;

    if (depth >= SIMPSON_MAX_DEPTH || Math.abs(delta) <= 15 * tol) {
      return leftSimpson + rightSimpson + delta / 15;
    }

    return (
      recurse(a, mid, tol / 2, leftSimpson, fa, fLeftMid, fm, depth + 1) +
      recurse(mid, b, tol / 2, rightSimpson, fm, fRightMid, fb, depth + 1)
    );
  }

  const fa = evalFn(lo);
  const mid = 0.5 * (lo + hi);
  const fm = evalFn(mid);
  const fb = evalFn(hi);
  const whole = simpsonStep(lo, hi, fa, fm, fb);

  const total = sign * recurse(lo, hi, SIMPSON_TOLERANCE, whole, fa, fm, fb, 0);
  if (!Number.isFinite(total)) {
    throw new CalcDomainError('Definite integral did not converge');
  }
  return m.bignumber(total);
}

function evaluateRPN(rpn, context) {
  const m = ensureMathEngine();
  const stack = [];
  const { angleUnit = 'DEG', ansVal = m.bignumber(0), xVal = null } = context || {};

  for (const node of rpn) {
    if (node.type === 'NUMBER') {
      stack.push(m.bignumber(node.value));
      continue;
    }

    if (node.type === 'CONST') {
      if (node.value === 'pi') stack.push(getPiBN(m));
      else if (node.value === 'e') stack.push(getEBN(m));
      else if (node.value === 'ans') stack.push(ansVal);
      continue;
    }

    if (node.type === 'VAR') {
      if (xVal === null) {
        throw new CalcSyntaxError('Variable "x" is only valid inside d/dx or ∫ expressions');
      }
      stack.push(xVal);
      continue;
    }

    if (node.type === 'CALC_DERIV') {
      const x0BN = evaluateRPN(node.x0RPN, context);
      stack.push(numericalDerivativeBN(node.fnRPN, x0BN, context));
      continue;
    }

    if (node.type === 'CALC_INTEG') {
      const aBN = evaluateRPN(node.aRPN, context);
      const bBN = evaluateRPN(node.bRPN, context);
      stack.push(adaptiveSimpsonBN(node.fnRPN, aBN, bBN, context));
      continue;
    }

    if (node.type === 'UNARY') {
      if (stack.length < 1) throw new CalcSyntaxError('Missing operand');
      const a = stack.pop();
      stack.push(node.value === 'u-' ? m.unaryMinus(a) : a);
      continue;
    }

    if (node.type === 'POSTFIX') {
      if (stack.length < 1) throw new CalcSyntaxError('Missing operand');
      const a = stack.pop();
      if (node.value === '!') {
        stack.push(computeFactorialBN(m, a));
      } else if (node.value === '%') {
        stack.push(m.divide(a, 100));
      }
      continue;
    }

    if (node.type === 'BINARY') {
      if (stack.length < 2) throw new CalcSyntaxError('Incomplete binary operation');
      const b = stack.pop();
      const a = stack.pop();

      if (node.value === '+') stack.push(m.add(a, b));
      else if (node.value === '-') stack.push(m.subtract(a, b));
      else if (node.value === '*') stack.push(m.multiply(a, b));
      else if (node.value === '/') {
        if (b.eq(0)) throw new CalcDomainError('Division by zero is undefined');
        stack.push(m.divide(a, b));
      } else if (node.value === 'mod') {
        if (b.eq(0)) throw new CalcDomainError('Modulo by zero is undefined');
        stack.push(m.mod(a, b));
      } else if (node.value === '^') {
        if (a.eq(0) && b.lt(0)) {
          throw new CalcDomainError('Division by zero in negative exponent');
        }
        if (a.lt(0) && !b.isInteger()) {
          throw new CalcDomainError('Non-real result: negative base with fractional exponent');
        }
        const res = m.pow(a, b);
        assertRealFiniteBN(res, 'Power result is non-real or overflows range');
        stack.push(res);
      }
      continue;
    }

    if (node.type === 'FUNC_CALL') {
      const { value: fn, argc } = node;

      if (fn === 'yroot' || fn === 'nthroot') {
        if (argc !== 2 || stack.length < 2) {
          throw new CalcSyntaxError(`${fn}(n, x) requires 2 arguments`);
        }
        const second = stack.pop();
        const first = stack.pop();
        // yroot(y, x) means y-th root of x; nthroot(x, n) follows math.js order
        const degree = fn === 'yroot' ? first : second;
        const radicand = fn === 'yroot' ? second : first;

        if (degree.eq(0)) {
          throw new CalcDomainError('Root degree cannot be zero');
        }
        if (radicand.lt(0)) {
          if (!degree.isInteger() || m.mod(degree, 2).eq(0)) {
            throw new CalcDomainError('Even or fractional root of a negative number is non-real');
          }
        }
        const res = m.nthRoot(radicand, degree);
        assertRealFiniteBN(res, 'Root evaluation failed');
        stack.push(res);
        continue;
      }

      if (argc !== 1 || stack.length < 1) {
        throw new CalcSyntaxError(`${fn}() expects 1 argument`);
      }

      const arg = stack.pop();
      let res;

      switch (fn) {
        case 'sin':
        case 'cos':
        case 'tan':
          res = evaluateTrigBN(m, fn, arg, angleUnit);
          break;
        case 'asin':
          if (arg.lt(-1) || arg.gt(1)) {
            throw new CalcDomainError('sin⁻¹ domain error: input must be in [-1, 1]');
          }
          res = fromRadiansBN(m, m.asin(arg), angleUnit);
          break;
        case 'acos':
          if (arg.lt(-1) || arg.gt(1)) {
            throw new CalcDomainError('cos⁻¹ domain error: input must be in [-1, 1]');
          }
          res = fromRadiansBN(m, m.acos(arg), angleUnit);
          break;
        case 'atan':
          res = fromRadiansBN(m, m.atan(arg), angleUnit);
          break;
        case 'sinh':
          res = m.sinh(arg);
          break;
        case 'cosh':
          res = m.cosh(arg);
          break;
        case 'tanh':
          res = m.tanh(arg);
          break;
        case 'log':
          if (arg.lte(0)) {
            throw new CalcDomainError('log₁₀ domain error: input must be > 0');
          }
          res = m.log10(arg);
          break;
        case 'ln':
          if (arg.lte(0)) {
            throw new CalcDomainError('ln domain error: input must be > 0');
          }
          res = m.log(arg);
          break;
        case 'sqrt':
          if (arg.lt(0)) {
            throw new CalcDomainError('Square root domain error: input must be ≥ 0');
          }
          res = m.sqrt(arg);
          break;
        case 'cbrt':
          res = m.cbrt(arg);
          break;
        case 'abs':
          res = m.abs(arg);
          break;
        default:
          throw new CalcSyntaxError(`Unsupported function "${fn}"`);
      }

      assertRealFiniteBN(res, `${fn}() produced a non-finite result`);
      stack.push(res);
    }
  }

  if (stack.length !== 1) {
    throw new CalcSyntaxError('Incomplete or malformed expression');
  }

  const finalVal = stack[0];
  assertRealFiniteBN(finalVal, 'Result is undefined or exceeds numeric range');
  return finalVal;
}

function evaluateExpression(expr, context) {
  const tokens = tokenize(expr);
  if (tokens.length === 0) return null;
  const rpn = compileTokensToRPN(tokens);
  return evaluateRPN(rpn, context);
}

function formatBigNumber(bn) {
  const m = ensureMathEngine();
  if (bn.eq(0)) return '0';

  const absVal = m.abs(bn);
  // Use scientific notation outside [1e-9, 1e15) for clean readability
  if (absVal.lt(m.bignumber('1e-9')) || absVal.gte(m.bignumber('1e15'))) {
    return m.format(bn, { notation: 'exponential', precision: 14 });
  }
  return m.format(bn, { notation: 'fixed', precision: 16 }).replace(/(\.\d*?[1-9])0+$|\.0+$/, '$1');
}

// ============================================================================
// 5. Application State, Persistence & UI Controller
// ============================================================================

const state = {
  expression: '',
  angleUnit: 'DEG',
  isSecondMode: false,
  justEvaluated: false,
  lastAnswer: '0',
  memory: '0',
  history: [],
  settings: {
    theme: 'dark', // 'system' | 'dark' | 'light'
    haptics: true,
  },
  activeCalculusTab: 'deriv',
  deferredInstallPrompt: null,
};

const dom = {};

function cacheDom() {
  dom.exprInput = document.getElementById('expression-input');
  dom.resultDisplay = document.getElementById('result-display');
  dom.resultText = document.getElementById('result-text');
  dom.indicatorAngle = document.getElementById('indicator-angle');
  dom.indicatorMemory = document.getElementById('indicator-memory');
  dom.indicatorSecond = document.getElementById('indicator-second');
  dom.angleBtnLabel = document.getElementById('angle-btn-label');
  dom.btn2nd = document.getElementById('btn-2nd');
  dom.copyResultBtn = document.getElementById('copy-result-btn');
  dom.copyToast = document.getElementById('copy-toast');
  dom.keypadGrid = document.querySelector('.keypad-grid');

  dom.historyPanel = document.getElementById('history-panel');
  dom.historyBackdrop = document.getElementById('history-backdrop');
  dom.historyList = document.getElementById('history-list');
  dom.historyClearBtn = document.getElementById('history-clear-btn');
  dom.historyToggleBtn = document.getElementById('history-toggle-btn');
  dom.historyCloseBtn = document.getElementById('history-close-btn');

  dom.calculusModal = document.getElementById('calculus-modal');
  dom.calculusForm = document.getElementById('calculus-form');
  dom.calcFxInput = document.getElementById('calc-fx-input');
  dom.calcX0Input = document.getElementById('calc-x0-input');
  dom.calcAInput = document.getElementById('calc-a-input');
  dom.calcBInput = document.getElementById('calc-b-input');
  dom.derivFields = document.getElementById('deriv-fields');
  dom.integFields = document.getElementById('integ-fields');
  dom.calcFormError = document.getElementById('calculus-form-error');
  dom.calcInsertTemplateBtn = document.getElementById('calc-insert-template-btn');

  dom.settingsModal = document.getElementById('settings-modal');
  dom.settingsOpenBtn = document.getElementById('settings-open-btn');
  dom.hapticsToggleBtn = document.getElementById('haptics-toggle-btn');

  dom.pwaInstallBtn = document.getElementById('pwa-install-btn');
  dom.settingsInstallRow = document.getElementById('settings-install-row');
  dom.settingsInstallBtn = document.getElementById('settings-install-btn');
  dom.iosInstallModal = document.getElementById('ios-install-modal');
  dom.offlineIndicator = document.getElementById('offline-indicator');
  dom.metaThemeColor = document.getElementById('meta-theme-color');
}

function triggerHaptic() {
  if (!state.settings.haptics) return;

  // Native Capacitor Haptics bridge when running in iOS/Android container
  const capHaptics = window.Capacitor?.Plugins?.Haptics;
  if (capHaptics && typeof capHaptics.impact === 'function') {
    capHaptics.impact({ style: 'LIGHT' }).catch(() => {});
    return;
  }

  if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
    try {
      navigator.vibrate(10);
    } catch {
      // Ignore vibration errors on restricted contexts
    }
  }
}

// ============================================================================
// 6. Theme & Settings Management (System Listener + Manual Override)
// ============================================================================

const systemDarkQuery = window.matchMedia('(prefers-color-scheme: dark)');

function applyTheme() {
  const pref = state.settings.theme;
  const effective = pref === 'system' ? (systemDarkQuery.matches ? 'dark' : 'light') : pref;
  document.documentElement.setAttribute('data-theme', effective);
  if (dom.metaThemeColor) {
    dom.metaThemeColor.setAttribute('content', effective === 'dark' ? '#07090f' : '#eef2f9');
  }

  // Sync native mobile status bar when packaged with Capacitor
  const capStatusBar = window.Capacitor?.Plugins?.StatusBar;
  if (capStatusBar) {
    try {
      capStatusBar.setStyle({ style: effective === 'dark' ? 'DARK' : 'LIGHT' });
      capStatusBar.setBackgroundColor({ color: effective === 'dark' ? '#07090f' : '#eef2f9' });
    } catch {
      // Ignore outside Capacitor runtime
    }
  }

  document.querySelectorAll('[data-theme-option]').forEach((btn) => {
    const active = btn.dataset.themeOption === pref;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', String(active));
  });
}

function loadPersistedState() {
  try {
    const savedHistory = localStorage.getItem(STORAGE_KEYS.HISTORY);
    if (savedHistory) {
      const parsed = JSON.parse(savedHistory);
      if (Array.isArray(parsed)) state.history = parsed;
    }
  } catch {
    state.history = [];
  }

  try {
    const savedSettings = localStorage.getItem(STORAGE_KEYS.SETTINGS);
    if (savedSettings) {
      const parsed = JSON.parse(savedSettings);
      if (parsed && typeof parsed === 'object') {
        if (['system', 'dark', 'light'].includes(parsed.theme)) {
          state.settings.theme = parsed.theme;
        }
        if (typeof parsed.haptics === 'boolean') {
          state.settings.haptics = parsed.haptics;
        }
      }
    }
  } catch {
    // Keep defaults
  }

  try {
    const savedMem = localStorage.getItem(STORAGE_KEYS.MEMORY);
    if (savedMem && !Number.isNaN(Number(savedMem))) {
      state.memory = savedMem;
    }
  } catch {
    state.memory = '0';
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEYS.HISTORY, JSON.stringify(state.history.slice(0, MAX_HISTORY_ITEMS)));
  } catch {
    // Ignore quota errors
  }
}

function saveSettings() {
  try {
    localStorage.setItem(STORAGE_KEYS.SETTINGS, JSON.stringify(state.settings));
  } catch {
    // Ignore quota errors
  }
}

function saveMemory() {
  try {
    localStorage.setItem(STORAGE_KEYS.MEMORY, state.memory);
  } catch {
    // Ignore quota errors
  }
}

// ============================================================================
// 7. Display & History Rendering
// ============================================================================

function updateIndicators() {
  dom.indicatorAngle.textContent = state.angleUnit;
  dom.angleBtnLabel.textContent = state.angleUnit;

  const memNonZero = state.memory !== '0' && Number(state.memory) !== 0;
  dom.indicatorMemory.hidden = !memNonZero;
  if (memNonZero) {
    dom.indicatorMemory.textContent = `M = ${state.memory}`;
  }

  dom.indicatorSecond.hidden = !state.isSecondMode;
  dom.btn2nd.classList.toggle('is-active', state.isSecondMode);
  dom.btn2nd.setAttribute('aria-pressed', String(state.isSecondMode));

  // Clean single-label swap on dual-function keys
  document.querySelectorAll('.key[data-primary-label]').forEach((key) => {
    key.textContent = state.isSecondMode ? key.dataset.secondLabel : key.dataset.primaryLabel;
    key.classList.toggle('is-shifted', state.isSecondMode);
  });
}

function updateLivePreview() {
  dom.exprInput.value = state.expression;
  dom.exprInput.scrollLeft = dom.exprInput.scrollWidth;

  if (!state.expression.trim()) {
    dom.resultDisplay.classList.remove('is-error', 'is-preview');
    dom.resultText.textContent = '0';
    return;
  }

  try {
    const m = ensureMathEngine();
    const bn = evaluateExpression(state.expression, {
      angleUnit: state.angleUnit,
      ansVal: m.bignumber(state.lastAnswer || '0'),
    });
    if (bn !== null) {
      dom.resultDisplay.classList.remove('is-error');
      dom.resultDisplay.classList.add('is-preview');
      dom.resultText.textContent = formatBigNumber(bn);
    }
  } catch (err) {
    // While typing incomplete expressions (e.g. "5+" or "sin("), avoid intrusive red error flashes
    if (err instanceof CalcDomainError) {
      dom.resultDisplay.classList.remove('is-preview');
      dom.resultDisplay.classList.add('is-error');
      dom.resultText.textContent = err.message;
    } else {
      dom.resultDisplay.classList.remove('is-error');
      dom.resultDisplay.classList.add('is-preview');
      dom.resultText.textContent = '…';
    }
  }
}

function commitEvaluation() {
  if (!state.expression.trim()) return;

  try {
    const m = ensureMathEngine();
    const bn = evaluateExpression(state.expression, {
      angleUnit: state.angleUnit,
      ansVal: m.bignumber(state.lastAnswer || '0'),
    });
    if (bn === null) return;

    const formatted = formatBigNumber(bn);
    dom.resultDisplay.classList.remove('is-error', 'is-preview');
    dom.resultText.textContent = formatted;

    state.lastAnswer = bn.toString();
    state.justEvaluated = true;

    // Push to persistent History
    state.history.unshift({
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      expression: state.expression,
      result: formatted,
      angleUnit: state.angleUnit,
      timestamp: Date.now(),
    });
    if (state.history.length > MAX_HISTORY_ITEMS) {
      state.history.length = MAX_HISTORY_ITEMS;
    }
    saveHistory();
    renderHistory();
  } catch (err) {
    dom.resultDisplay.classList.remove('is-preview');
    dom.resultDisplay.classList.add('is-error');
    dom.resultText.textContent = err.message || 'Invalid expression';
  }
}

function renderHistory() {
  dom.historyClearBtn.disabled = state.history.length === 0;
  dom.historyList.textContent = '';

  if (state.history.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'history-empty';
    empty.innerHTML =
      '<span>No calculations yet</span><span>Enter an expression or open <strong>d/dx</strong> / <strong>∫</strong> to begin.</span>';
    dom.historyList.appendChild(empty);
    return;
  }

  for (const item of state.history) {
    const card = document.createElement('article');
    card.className = 'history-item';
    card.setAttribute('role', 'listitem');

    const top = document.createElement('div');
    top.className = 'history-item-top';

    const exprBtn = document.createElement('button');
    exprBtn.type = 'button';
    exprBtn.className = 'history-expr-btn';
    exprBtn.textContent = item.expression;
    exprBtn.title = 'Reuse expression';
    exprBtn.addEventListener('click', () => {
      triggerHaptic();
      state.expression = item.expression;
      state.justEvaluated = false;
      updateLivePreview();
      closeHistoryDrawer();
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'history-delete-btn';
    delBtn.setAttribute('aria-label', 'Delete history entry');
    delBtn.textContent = '×';
    delBtn.addEventListener('click', () => {
      triggerHaptic();
      state.history = state.history.filter((h) => h.id !== item.id);
      saveHistory();
      renderHistory();
    });

    top.append(exprBtn, delBtn);

    const bottom = document.createElement('div');
    bottom.className = 'history-item-bottom';

    const resBtn = document.createElement('button');
    resBtn.type = 'button';
    resBtn.className = 'history-result-btn';
    resBtn.textContent = `= ${item.result}`;
    resBtn.title = 'Insert result into expression';
    resBtn.addEventListener('click', () => {
      triggerHaptic();
      if (state.justEvaluated || !state.expression) {
        state.expression = item.result;
        state.justEvaluated = false;
      } else {
        state.expression += item.result;
      }
      updateLivePreview();
      closeHistoryDrawer();
    });

    const meta = document.createElement('span');
    meta.className = 'history-meta';
    meta.textContent = item.angleUnit;

    bottom.append(resBtn, meta);
    card.append(top, bottom);
    dom.historyList.appendChild(card);
  }
}

// ============================================================================
// 8. Keypad & Expression Mutation Helpers
// ============================================================================

const CHAIN_OPERATORS = new Set(['+', '-', '*', '/', '^', '%', '!']);

function appendToken(token) {
  if (state.justEvaluated) {
    if (CHAIN_OPERATORS.has(token)) {
      // Chain seamlessly from the committed result
      state.expression = dom.resultDisplay.classList.contains('is-error') ? '' : dom.resultText.textContent;
    } else {
      state.expression = '';
    }
    state.justEvaluated = false;
  }

  state.expression += token;
  updateLivePreview();
}

function toggleSign() {
  if (!state.expression) {
    state.expression = '-';
    updateLivePreview();
    return;
  }

  if (state.justEvaluated && !dom.resultDisplay.classList.contains('is-error')) {
    const val = dom.resultText.textContent;
    state.expression = val.startsWith('-') ? val.slice(1) : `-${val}`;
    state.justEvaluated = false;
    updateLivePreview();
    return;
  }

  // Toggle unary minus on trailing number token if present
  const match = state.expression.match(/(\(-(\d+(?:\.\d*)?)\)|-(\d+(?:\.\d*)?)|(\d+(?:\.\d*)?))$/);
  if (match) {
    const full = match[0];
    const start = state.expression.length - full.length;
    if (full.startsWith('(-') && full.endsWith(')')) {
      state.expression = state.expression.slice(0, start) + full.slice(2, -1);
    } else if (full.startsWith('-')) {
      state.expression = state.expression.slice(0, start) + full.slice(1);
    } else {
      state.expression = state.expression.slice(0, start) + `(-${full})`;
    }
  } else {
    state.expression = `-(${state.expression})`;
  }
  updateLivePreview();
}

function applyReciprocal() {
  if (!state.expression) {
    state.expression = '1/(';
  } else if (state.justEvaluated && !dom.resultDisplay.classList.contains('is-error')) {
    state.expression = `1/(${dom.resultText.textContent})`;
    state.justEvaluated = false;
  } else {
    state.expression = `1/(${state.expression})`;
  }
  updateLivePreview();
}

function deleteLastCharacter() {
  if (state.justEvaluated) {
    state.justEvaluated = false;
  }
  if (!state.expression) return;

  // Remove multi-char function prefix cleanly when at trailing boundary
  const funcMatch = state.expression.match(/(?:asin|acos|atan|sinh|cosh|tanh|yroot|deriv|integ|sqrt|cbrt|sin|cos|tan|log|abs|ln)\($/);
  if (funcMatch) {
    state.expression = state.expression.slice(0, -funcMatch[0].length);
  } else if (state.expression.endsWith('Ans')) {
    state.expression = state.expression.slice(0, -3);
  } else {
    state.expression = state.expression.slice(0, -1);
  }
  updateLivePreview();
}

function clearAll() {
  state.expression = '';
  state.justEvaluated = false;
  dom.resultDisplay.classList.remove('is-error', 'is-preview');
  dom.resultText.textContent = '0';
  dom.exprInput.value = '';
}

function getCurrentNumericValueBN() {
  const m = ensureMathEngine();
  if (state.expression.trim()) {
    const bn = evaluateExpression(state.expression, {
      angleUnit: state.angleUnit,
      ansVal: m.bignumber(state.lastAnswer || '0'),
    });
    if (bn !== null) return bn;
  }
  return m.bignumber(state.lastAnswer || '0');
}

function handleMemoryAction(action) {
  const m = ensureMathEngine();
  if (action === 'memory-clear') {
    state.memory = '0';
    saveMemory();
    updateIndicators();
    return;
  }

  if (action === 'memory-recall') {
    appendToken(state.memory);
    return;
  }

  try {
    const current = getCurrentNumericValueBN();
    const memBN = m.bignumber(state.memory || '0');
    const next = action === 'memory-add' ? m.add(memBN, current) : m.subtract(memBN, current);
    state.memory = formatBigNumber(next);
    saveMemory();
    updateIndicators();
  } catch (err) {
    dom.resultDisplay.classList.remove('is-preview');
    dom.resultDisplay.classList.add('is-error');
    dom.resultText.textContent = err.message || 'Cannot store invalid expression in memory';
  }
}

// ============================================================================
// 9. Drawers & Modals (History, Guided Calculus, Settings, iOS Install)
// ============================================================================

function openHistoryDrawer() {
  dom.historyPanel.classList.add('is-open');
  dom.historyBackdrop.hidden = false;
  dom.historyToggleBtn.setAttribute('aria-expanded', 'true');
  dom.historyCloseBtn.focus();
}

function closeHistoryDrawer() {
  dom.historyPanel.classList.remove('is-open');
  dom.historyBackdrop.hidden = true;
  dom.historyToggleBtn.setAttribute('aria-expanded', 'false');
}

function openModal(modalEl, focusTarget) {
  modalEl.hidden = false;
  if (focusTarget) focusTarget.focus();
}

function closeModal(modalEl) {
  modalEl.hidden = true;
}

function switchCalculusTab(tab) {
  state.activeCalculusTab = tab;
  const isDeriv = tab === 'deriv';

  document.getElementById('tab-deriv').classList.toggle('is-active', isDeriv);
  document.getElementById('tab-deriv').setAttribute('aria-selected', String(isDeriv));
  document.getElementById('tab-integ').classList.toggle('is-active', !isDeriv);
  document.getElementById('tab-integ').setAttribute('aria-selected', String(!isDeriv));

  dom.derivFields.hidden = !isDeriv;
  dom.integFields.hidden = isDeriv;
  dom.calcFormError.hidden = true;
}

function openCalculusModal(tab) {
  switchCalculusTab(tab);
  openModal(dom.calculusModal, dom.calcFxInput);
}

function buildCalculusExpressionFromForm() {
  const fx = dom.calcFxInput.value.trim();
  if (!fx) {
    throw new CalcSyntaxError('Please enter a function f(x), e.g. x^2 + sin(x)');
  }

  // Validate f(x) compiles cleanly before building expression
  compileTokensToRPN(tokenize(fx));

  if (state.activeCalculusTab === 'deriv') {
    const x0 = dom.calcX0Input.value.trim();
    if (!x0) throw new CalcSyntaxError('Please enter an evaluation point x₀');
    compileTokensToRPN(tokenize(x0));
    return `deriv(${fx}, ${x0})`;
  }

  const a = dom.calcAInput.value.trim();
  const b = dom.calcBInput.value.trim();
  if (!a || !b) throw new CalcSyntaxError('Please enter both lower bound (a) and upper bound (b)');
  compileTokensToRPN(tokenize(a));
  compileTokensToRPN(tokenize(b));
  return `integ(${fx}, ${a}, ${b})`;
}

// ============================================================================
// 10. PWA Install Prompt, Offline Indicator & Service Worker Registration
// ============================================================================

function setupPWA() {
  // ONLY register Service Worker in production builds; in dev/preview, actively clear stale SWs & caches
  if ('serviceWorker' in navigator) {
    if (import.meta.env.PROD) {
      window.addEventListener('load', () => {
        navigator.serviceWorker.register('/service-worker.js').catch(() => {
          // Silent in unsupported contexts
        });
      });
    } else {
      navigator.serviceWorker
        .getRegistrations()
        .then((regs) => Promise.all(regs.map((reg) => reg.unregister())))
        .catch(() => {});
      if ('caches' in window) {
        caches
          .keys()
          .then((keys) => Promise.all(keys.map((key) => caches.delete(key))))
          .catch(() => {});
      }
    }
  }

  // Connectivity indicator
  const syncOnlineStatus = () => {
    if (dom.offlineIndicator) {
      dom.offlineIndicator.hidden = navigator.onLine;
    }
  };
  syncOnlineStatus();
  window.addEventListener('online', syncOnlineStatus);
  window.addEventListener('offline', syncOnlineStatus);

  // Detect already-installed standalone mode
  const isStandalone =
    window.matchMedia('(display-mode: standalone)').matches ||
    window.navigator.standalone === true;

  const setInstallVisible = (visible) => {
    if (dom.pwaInstallBtn) {
      dom.pwaInstallBtn.hidden = !visible;
    }
    if (dom.settingsInstallRow) {
      dom.settingsInstallRow.hidden = !visible;
    }
  };

  if (isStandalone || window.Capacitor?.isNativePlatform?.()) {
    setInstallVisible(false);
    return;
  }

  const isIOS = /iphone|ipad|ipod/i.test(window.navigator.userAgent);
  if (isIOS) {
    setInstallVisible(true);
  }

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    setInstallVisible(true);
  });

  window.addEventListener('appinstalled', () => {
    state.deferredInstallPrompt = null;
    setInstallVisible(false);
  });

  const handleInstallTrigger = async () => {
    triggerHaptic();
    if (state.deferredInstallPrompt) {
      await state.deferredInstallPrompt.prompt();
      const choice = await state.deferredInstallPrompt.userChoice;
      if (choice.outcome === 'accepted') {
        state.deferredInstallPrompt = null;
        setInstallVisible(false);
      }
      return;
    }
    if (isIOS) {
      closeModal(dom.settingsModal);
      openModal(dom.iosInstallModal);
    }
  };

  if (dom.pwaInstallBtn) {
    dom.pwaInstallBtn.addEventListener('click', handleInstallTrigger);
  }
  if (dom.settingsInstallBtn) {
    dom.settingsInstallBtn.addEventListener('click', handleInstallTrigger);
  }
}

// ============================================================================
// 11. Event Listeners & Keyboard Navigation
// ============================================================================

function bindEvents() {
  // Keypad click delegation
  dom.keypadGrid.addEventListener('click', (event) => {
    const btn = event.target.closest('button.key');
    if (!btn) return;
    triggerHaptic();

    if (btn.dataset.action) {
      switch (btn.dataset.action) {
        case 'toggle-2nd':
          state.isSecondMode = !state.isSecondMode;
          updateIndicators();
          return;
        case 'toggle-angle':
          state.angleUnit = state.angleUnit === 'DEG' ? 'RAD' : 'DEG';
          updateIndicators();
          updateLivePreview();
          return;
        case 'clear-all':
          clearAll();
          return;
        case 'delete':
          deleteLastCharacter();
          return;
        case 'evaluate':
          commitEvaluation();
          return;
        case 'toggle-sign':
          toggleSign();
          return;
        case 'reciprocal':
          applyReciprocal();
          return;
        case 'memory-clear':
        case 'memory-recall':
        case 'memory-add':
        case 'memory-sub':
          handleMemoryAction(btn.dataset.action);
          return;
      }
    }

    if (btn.dataset.primaryAction) {
      if (state.isSecondMode && btn.dataset.secondInsert) {
        appendToken(btn.dataset.secondInsert);
      } else if (btn.dataset.primaryAction === 'open-deriv') {
        openCalculusModal('deriv');
      } else if (btn.dataset.primaryAction === 'open-integ') {
        openCalculusModal('integ');
      }
      return;
    }

    if (btn.dataset.primaryInsert) {
      appendToken(state.isSecondMode ? btn.dataset.secondInsert : btn.dataset.primaryInsert);
      return;
    }

    if (btn.dataset.insert) {
      appendToken(btn.dataset.insert);
    }
  });

  // Allow direct manual expression editing in the display input
  dom.exprInput.addEventListener('input', () => {
    state.expression = dom.exprInput.value;
    state.justEvaluated = false;
    updateLivePreview();
  });

  // Tappable DEG/RAD status chip
  if (dom.indicatorAngle) {
    dom.indicatorAngle.addEventListener('click', () => {
      triggerHaptic();
      state.angleUnit = state.angleUnit === 'DEG' ? 'RAD' : 'DEG';
      updateIndicators();
      updateLivePreview();
    });
  }

  // Copy result button with floating frosted toast
  let copyToastTimer = null;
  const showCopyToast = (label) => {
    if (!dom.copyToast) return;
    dom.copyToast.textContent = label;
    dom.copyToast.classList.add('is-visible');
    if (copyToastTimer) clearTimeout(copyToastTimer);
    copyToastTimer = setTimeout(() => {
      dom.copyToast.classList.remove('is-visible');
    }, 1400);
  };

  dom.copyResultBtn.addEventListener('click', async () => {
    triggerHaptic();
    const text = dom.resultText.textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showCopyToast('Copied');
    } catch {
      try {
        const temp = document.createElement('textarea');
        temp.value = text;
        temp.setAttribute('readonly', '');
        temp.style.position = 'fixed';
        temp.style.opacity = '0';
        document.body.appendChild(temp);
        temp.select();
        document.execCommand('copy');
        document.body.removeChild(temp);
        showCopyToast('Copied');
      } catch {
        showCopyToast('Copy failed');
      }
    }
  });

  // History drawer & clear controls
  dom.historyToggleBtn.addEventListener('click', () => {
    triggerHaptic();
    openHistoryDrawer();
  });
  dom.historyCloseBtn.addEventListener('click', closeHistoryDrawer);
  dom.historyBackdrop.addEventListener('click', closeHistoryDrawer);

  // Mobile bottom-sheet swipe-down gesture to close History drawer
  let touchStartY = 0;
  dom.historyPanel.addEventListener(
    'touchstart',
    (event) => {
      if (event.touches.length === 1 && dom.historyList.scrollTop <= 0) {
        touchStartY = event.touches[0].clientY;
      } else {
        touchStartY = 0;
      }
    },
    { passive: true }
  );
  dom.historyPanel.addEventListener(
    'touchend',
    (event) => {
      if (!touchStartY || event.changedTouches.length !== 1) return;
      const deltaY = event.changedTouches[0].clientY - touchStartY;
      touchStartY = 0;
      if (deltaY > 72 && window.innerWidth <= 640) {
        closeHistoryDrawer();
      }
    },
    { passive: true }
  );

  dom.historyClearBtn.addEventListener('click', () => {
    triggerHaptic();
    state.history = [];
    saveHistory();
    renderHistory();
  });

  // Calculus Modal events
  document.querySelectorAll('[data-calc-tab]').forEach((tabBtn) => {
    tabBtn.addEventListener('click', () => {
      triggerHaptic();
      switchCalculusTab(tabBtn.dataset.calcTab);
    });
  });

  document.querySelectorAll('.snippet-btn').forEach((snippetBtn) => {
    snippetBtn.addEventListener('click', () => {
      triggerHaptic();
      const snippet = snippetBtn.dataset.snippet || '';
      const start = dom.calcFxInput.selectionStart ?? dom.calcFxInput.value.length;
      const end = dom.calcFxInput.selectionEnd ?? dom.calcFxInput.value.length;
      const current = dom.calcFxInput.value;
      dom.calcFxInput.value = current.slice(0, start) + snippet + current.slice(end);
      dom.calcFxInput.focus();
      dom.calcFxInput.setSelectionRange(start + snippet.length, start + snippet.length);
    });
  });

  dom.calcInsertTemplateBtn.addEventListener('click', () => {
    triggerHaptic();
    try {
      const expr = buildCalculusExpressionFromForm();
      state.expression = state.justEvaluated || !state.expression ? expr : state.expression + expr;
      state.justEvaluated = false;
      closeModal(dom.calculusModal);
      updateLivePreview();
    } catch (err) {
      dom.calcFormError.textContent = err.message;
      dom.calcFormError.hidden = false;
    }
  });

  dom.calculusForm.addEventListener('submit', (event) => {
    event.preventDefault();
    triggerHaptic();
    try {
      const expr = buildCalculusExpressionFromForm();
      state.expression = expr;
      state.justEvaluated = false;
      closeModal(dom.calculusModal);
      updateLivePreview();
      commitEvaluation();
    } catch (err) {
      dom.calcFormError.textContent = err.message;
      dom.calcFormError.hidden = false;
    }
  });

  // Settings Modal events
  dom.settingsOpenBtn.addEventListener('click', () => {
    triggerHaptic();
    openModal(dom.settingsModal);
  });

  document.querySelectorAll('[data-theme-option]').forEach((btn) => {
    btn.addEventListener('click', () => {
      triggerHaptic();
      state.settings.theme = btn.dataset.themeOption;
      saveSettings();
      applyTheme();
    });
  });

  dom.hapticsToggleBtn.addEventListener('click', () => {
    state.settings.haptics = !state.settings.haptics;
    dom.hapticsToggleBtn.setAttribute('aria-checked', String(state.settings.haptics));
    saveSettings();
    triggerHaptic();
  });

  // OS-level dark/light theme listener
  systemDarkQuery.addEventListener('change', () => {
    if (state.settings.theme === 'system') {
      applyTheme();
    }
  });

  // Modal close buttons & backdrop clicks
  document.querySelectorAll('[data-close-modal]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = document.getElementById(btn.dataset.closeModal);
      if (target) closeModal(target);
    });
  });

  [dom.calculusModal, dom.settingsModal, dom.iosInstallModal].forEach((modal) => {
    modal.addEventListener('click', (event) => {
      if (event.target === modal) closeModal(modal);
    });
  });

  // Global Keyboard Navigation & Calculator Shortcuts
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      if (!dom.calculusModal.hidden) {
        closeModal(dom.calculusModal);
        return;
      }
      if (!dom.settingsModal.hidden) {
        closeModal(dom.settingsModal);
        return;
      }
      if (!dom.iosInstallModal.hidden) {
        closeModal(dom.iosInstallModal);
        return;
      }
      if (dom.historyPanel.classList.contains('is-open')) {
        closeHistoryDrawer();
        return;
      }
      clearAll();
      return;
    }

    // Do not hijack typing inside modal inputs or when user is directly editing the expression input
    const activeTag = document.activeElement?.tagName;
    if (!dom.calculusModal.hidden || !dom.settingsModal.hidden || !dom.iosInstallModal.hidden) {
      return;
    }

    if (document.activeElement === dom.exprInput) {
      if (event.key === 'Enter') {
        event.preventDefault();
        commitEvaluation();
      }
      return;
    }

    // Allow standard Tab / Space / Enter activation on focused buttons
    if (activeTag === 'BUTTON' && (event.key === 'Enter' || event.key === ' ')) {
      if (event.key === 'Enter') return; // let button click naturally
    }

    if (/^[0-9.()+\-*/%^!]$/.test(event.key)) {
      event.preventDefault();
      appendToken(event.key);
    } else if (event.key === 'Enter' || event.key === '=') {
      event.preventDefault();
      commitEvaluation();
    } else if (event.key === 'Backspace') {
      event.preventDefault();
      deleteLastCharacter();
    }
  });
}

// ============================================================================
// 12. Bootstrap
// ============================================================================

async function bootstrap() {
  cacheDom();
  loadPersistedState();
  applyTheme();
  dom.hapticsToggleBtn.setAttribute('aria-checked', String(state.settings.haptics));
  updateIndicators();
  renderHistory();
  bindEvents();
  setupPWA();

  try {
    await loadMathFallbackIfNeeded();
    updateLivePreview();
  } catch (err) {
    dom.resultDisplay.classList.add('is-error');
    dom.resultText.textContent = err.message;
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap);
} else {
  bootstrap();
}
