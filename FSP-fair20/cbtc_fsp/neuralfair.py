"""Neural controls for the canonical, finite-horizon synthetic experiment.

Inference uses only the respective player's quantized observation and own
action history. Evaluating the networks on the finite alphabet once per
rollout batch makes CPU sampling inexpensive and yields ordinary TabularPolicy
objects at export. No model is fit to evaluation episodes.
"""
import numpy as np
from numba import njit

from .fast_orlc import OPP_SCRIPT_S1, _nb_scripted_attacker
from .fast_sim import (pack_params, nb_init_state, nb_encode_obs_and_masks,
                       nb_step_one_slot, _nb_atk_cost)
from .observations import TabularPolicy


_WIDTH = 32
_BATCH = 1024
_ETA = .1
_REPLAY = 120_000
_RESERVOIR = 65_536
_UPDATES = 3
_MINIBATCH = 512
_TARGET_INTERVAL = 48
_EPOCHS = 3
_PPO_MINIBATCH = 1024


def _other_histories(cfg, meta):
    """Enumerate the other player's own masks without hidden simulator state."""
    masks = {}

    def visit(h, previous, commitment, remaining):
        mask = 1
        for a in range(9):
            if a and commitment and a != previous:
                continue
            cost = _nb_atk_cost(previous, a, 2, 0, meta, cfg.switch_surcharge)
            if cost > remaining + 1.e-9:
                continue
            mask |= 1 << a
            if len(h) == 7:
                continue
            delay = 0
            if a and commitment:
                delay = commitment - 1
            elif a and a != previous:
                delay = max(0, int(meta[1 + (a - 1) % 4, 1]) - 1)
            for obs in range(2 if a else 1):
                visit(h + (a, obs), a, delay, max(0., remaining - cost))
        masks[h] = mask

    visit((0,), 0, 0, cfg.B_A0)
    return masks


class _Alphabet:
    """Lossless padded encoding of up to four observations and three moves."""
    def __init__(self, histories, actions):
        self.keys = sorted(histories, key=len)
        ids = {key: i for i, key in enumerate(self.keys)}
        self.masks = np.array([histories[h] for h in self.keys], dtype=np.int64)
        self.legal = (self.masks[:, None] & (1 << np.arange(actions))) != 0
        n_inner = sum(len(k) < 7 for k in self.keys)
        obs_count = 768 if actions == 5 else 2
        self.edge = np.full((n_inner, actions, obs_count), -1, dtype=np.int32)
        width = 17 if actions == 5 else 2
        # Extra copy of the current observation shares weights across slots.
        self.x = np.zeros((len(ids), 5 * width + 3 * actions), dtype=np.float32)
        for i, h in enumerate(self.keys):
            if len(h) > 1:
                self.edge[ids[h[:-2]], h[-2], h[-1]] = i
            for j, obs in enumerate(h[::2]):
                x = self.x[i, j * width : (j + 1) * width]
                if actions == 5:
                    x[0] = 2 * (obs // 384) - 1
                    x[1] = 2 * (obs // 192 % 2) - 1
                    x[2 + (obs // 48) % 4] = 1
                    x[6 + (obs // 12) % 4] = 1
                    x[10 + (obs // 4) % 3] = 1
                    x[13 + obs % 4] = 1
                else:
                    x[obs] = 1
            self.x[i, 4 * width : 5 * width] = x
            for j, action in enumerate(h[1::2]):
                self.x[i, 5 * width + j * actions + action] = 1

    def export(self, network):
        p = _softmax(network.forward(self.x)[1], self.legal).astype(float)
        if not np.isfinite(p).all():
            raise FloatingPointError("non-finite neural policy")
        p /= p.sum(axis=1, keepdims=True)
        return TabularPolicy(p.shape[1], dict(zip(self.keys, p)))


@njit(cache=True)
def _draw(p, u):
    last = 0
    for j in range(len(p)):
        if p[j] > 0.:
            last = j
            u -= p[j]
            if u <= 0.:
                break
    return last


@njit(cache=True)
def _rollout(ip, fp, meta, probs, seeds, draws, scripts, nfsp,
             dedge, dmask, dp, aedge, amask, ap):
    """Play actual independent episodes, including the final forced slot."""
    n = len(seeds)
    nodes = np.zeros((2, n, 4), dtype=np.int32)
    acts = np.zeros_like(nodes)
    utilities = np.empty(n, dtype=np.float32)
    for i in range(n):
        seed = seeds[i]
        st = nb_init_state(seed, ip, fp)
        od, oa, md, ma = nb_encode_obs_and_masks(
            ip, fp, meta, st[7], st[13], st[14], st[15], st[18], st[23], st[24])
        if od != 0 or oa != 0:
            raise ValueError("unexpected initial observation")
        d = a = 0
        # NFSP chooses one mode per player for the whole episode.
        dm = 1 if nfsp and draws[i, 8] < _ETA else 0
        am = 1 if nfsp and draws[i, 9] < _ETA else 0
        for t in range(5):
            ad = aa = 0
            if t < 4:
                if d < 0 or md != dmask[d]:
                    raise ValueError("defender history or mask mismatch")
                ad = _draw(dp[dm, d], draws[i, t])
                if nfsp:
                    if a < 0 or ma != amask[a]:
                        raise ValueError("opponent history or mask mismatch")
                    aa = _draw(ap[am, a], draws[i, t + 4])
                else:
                    aa = _nb_scripted_attacker(OPP_SCRIPT_S1 + scripts[i],
                                                t, oa, ma, ip[0], ip[13])
                nodes[0, i, t], nodes[1, i, t] = d, a
                acts[0, i, t], acts[1, i, t] = ad, aa
            if not ((md >> ad) & 1) or not ((ma >> aa) & 1):
                raise ValueError("illegal move")
            od, oa, md, ma, term, loss = nb_step_one_slot(
                seed, ad, aa, ip, fp, meta, probs, *st)
            if t < 3:
                d = dedge[d, ad, od]
                if nfsp:
                    a = aedge[a, aa, oa]
        if not term:
            raise ValueError("incomplete episode")
        # Positive affine scaling of -J/Jmax. The other player receives -u.
        utilities[i] = 8. * (.875 - loss)
    return nodes, acts, utilities


def _softmax(logits, legal):
    y = np.where(legal, logits, np.float32(-1e30))
    p = np.exp(y - y.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class _MLP:
    """A differentiable tanh hidden layer with independent Adam moments."""
    def __init__(self, n_in, n_out, rng):
        self.params = [
            rng.normal(0, 1 / np.sqrt(n_in), (n_in, _WIDTH)).astype(np.float32),
            np.zeros(_WIDTH, dtype=np.float32),
            rng.normal(0, .03, (_WIDTH, n_out)).astype(np.float32),
            np.zeros(n_out, dtype=np.float32)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.steps = 0

    def forward(self, x):
        w1, b1, w2, b2 = self.params
        h = np.tanh(x @ w1 + b1)
        return h, h @ w2 + b2

    def update(self, x, h, grad, lr):
        grad = grad / len(x)
        dh = (grad @ self.params[2].T) * (1 - h * h)
        gradients = (x.T @ dh, dh.sum(0), h.T @ grad, grad.sum(0))
        self.steps += 1
        eta = lr / (1 - .9 ** self.steps)
        scale = 1 / (1 - .999 ** self.steps)
        for p, m, v, g in zip(self.params, self.m, self.v, gradients):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= eta * m / (np.sqrt(v * scale) + 1.e-8)


def _ppo_grad(p, action, old, advantage, entropy):
    """Gradient of negative clipped objective minus entropy bonus."""
    rows = np.arange(len(action))
    ratio = p[rows, action] / old
    active = np.where(advantage >= 0, ratio <= 1.2, ratio >= .8)
    logp = np.log(np.maximum(p, 1.e-30))
    grad = entropy * p * (logp - (p * logp).sum(1, keepdims=True))
    delta = p.copy()
    delta[rows, action] -= 1
    return grad + (active * ratio * advantage)[:, None] * delta


class _PPO:
    def __init__(self, alphabet, rng):
        self.data = alphabet
        self.rng = rng
        self.actor = _MLP(alphabet.x.shape[1], alphabet.legal.shape[1], rng)
        self.critic = _MLP(alphabet.x.shape[1], 1, rng)
        self.decisions = 0

    def policy(self):
        return _softmax(self.actor.forward(self.data.x)[1], self.data.legal)[None, :, :]

    def learn(self, nodes, acts, utility, old_pi, progress):
        # gamma=lambda=1 and terminal-only rewards give GAE = return - V.
        # Forced steps have zero policy gradient and are retained in histories.
        i, t = np.nonzero(self.data.masks[nodes] != 1)
        ids = nodes[i, t]
        self.decisions += len(ids)
        x = self.data.x[ids]
        legal = self.data.legal[ids]
        actions = acts[i, t]
        returns = utility[i]
        old = np.maximum(old_pi[0, ids, actions], 1.e-30)
        adv = returns - self.critic.forward(x)[1][:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1.e-8)
        lr = .002 * (1 - .9 * progress)
        entropy = .01 * (1 - .9 * progress)
        for _ in range(_EPOCHS):
            perm = self.rng.permutation(len(ids))
            for j in range(0, len(ids), _PPO_MINIBATCH):
                ix = perm[j:j + _PPO_MINIBATCH]
                inputs = x[ix]
                h, logits = self.actor.forward(inputs)
                p = _softmax(logits, legal[ix])
                g = _ppo_grad(p, actions[ix], old[ix], adv[ix], entropy)
                self.actor.update(inputs, h, g, lr)
                h, v = self.critic.forward(inputs)
                self.critic.update(inputs, h, v - returns[ix, None], lr)


@njit(cache=True)
def _remember(nodes, acts, utility, masks, mode, coins,
              transitions, rewards, reservoir, seen, labels):
    """DQN FIFO replay and Algorithm R for the supervised BR stream."""
    for i in range(len(nodes)):
        following = -1
        for t in range(3, -1, -1):
            s = nodes[i, t]
            if masks[s] == 1:
                continue
            a = acts[i, t]
            k = seen % len(transitions)
            transitions[k, 0] = s
            transitions[k, 1] = a
            transitions[k, 2] = following
            rewards[k] = utility[i] if following < 0 else 0.
            seen += 1
            following = s
            if mode[i] < _ETA:
                k = labels if labels < len(reservoir) else int(coins[i, t] * (labels + 1))
                if k < len(reservoir):
                    reservoir[k, 0] = s
                    reservoir[k, 1] = a
                labels += 1
    return seen, labels


class _NFSP:
    def __init__(self, alphabet, rng):
        self.data = alphabet
        self.rng = rng
        shape = (alphabet.x.shape[1], alphabet.legal.shape[1])
        self.q = _MLP(*shape, rng)
        self.target = _MLP(*shape, rng)
        self.average = _MLP(*shape, rng)
        self.sync_target()
        self.transitions = np.empty((_REPLAY, 3), dtype=np.int32)
        self.rewards = np.empty(_REPLAY, dtype=np.float32)
        self.reservoir = np.empty((_RESERVOIR, 2), dtype=np.int32)
        self.seen = self.labels = self.br_episodes = 0

    def sync_target(self):
        for target, source in zip(self.target.params, self.q.params):
            target[:] = source

    def policy(self, progress):
        greedy = np.where(self.data.legal, self.q.forward(self.data.x)[1], -np.inf).argmax(1)
        eps = .16 - .14 * progress
        br = (eps * self.data.legal / self.data.legal.sum(1, keepdims=True)).astype(np.float32)
        br[np.arange(len(greedy)), greedy] += 1 - eps
        avg = _softmax(self.average.forward(self.data.x)[1], self.data.legal)
        return np.stack((avg, br))

    def learn(self, nodes, acts, utility, mode, progress):
        self.br_episodes += int((mode < _ETA).sum())
        self.seen, self.labels = _remember(
            nodes, acts, utility, self.data.masks, mode, self.rng.random(nodes.shape),
            self.transitions, self.rewards, self.reservoir, self.seen, self.labels)
        rows = np.arange(_MINIBATCH)
        lr = .002 * (1 - .75 * progress)
        for _ in range(_UPDATES):
            # gamma=1. The next non-forced decision is the bootstrap point.
            k = self.rng.integers(min(_REPLAY, self.seen), size=_MINIBATCH)
            s, a, nxt = self.transitions[k].T
            y = self.rewards[k]
            nonterminal = nxt >= 0
            next_ids = nxt[nonterminal]
            pred = self.target.forward(self.data.x[next_ids])[1]
            y[nonterminal] = np.where(self.data.legal[next_ids], pred, -np.inf).max(1)
            inputs = self.data.x[s]
            h, q = self.q.forward(inputs)
            g = np.zeros_like(q)
            g[rows, a] = q[rows, a] - y
            self.q.update(inputs, h, g, lr)
            if self.q.steps % _TARGET_INTERVAL == 0:
                self.sync_target()
            if self.labels:
                k = self.rng.integers(min(_RESERVOIR, self.labels), size=_MINIBATCH)
                s, a = self.reservoir[k].T
                inputs = self.data.x[s]
                h, logits = self.average.forward(inputs)
                g = _softmax(logits, self.data.legal[s])
                g[rows, a] -= 1
                self.average.update(inputs, h, g, lr)

    def stats(self):
        return dict(decisions=self.seen, br_episodes=self.br_episodes,
                    br_labels=self.labels, dqn_updates=self.q.steps,
                    sl_updates=self.average.steps, histories=len(self.data.keys))


def train_neural(cfg, method, budget, seed):
    """Return the frozen defender, optional self-play opponent and audit data."""
    from .fair_common import defender_histories

    if method not in ("NFSP", "PPO") or budget <= 0 or int(budget) != budget:
        raise ValueError("expected NFSP or PPO and positive integer episode budget")
    ip, fp, meta, probs = pack_params(cfg)
    if tuple(ip[[0, 2, 3, 8, 9, 12, 13, 17, 18, 19]]) != (2, 5, 4, 2, 2, 0, 0, 5, 9, 1):
        raise ValueError("neural baselines require canonical observation and action spaces")
    rng_env, rng_act, rng_d, rng_a = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    defender = _Alphabet(defender_histories(), 5)
    nfsp = method == "NFSP"
    if nfsp:
        other = _Alphabet(_other_histories(cfg, meta), 9)
        d, a = _NFSP(defender, rng_d), _NFSP(other, rng_a)
    else:
        other = defender  # unused by the fixed scripted mixture
        d = _PPO(defender, rng_d)
    used = 0
    script_counts = np.zeros(6, dtype=np.int64)
    while used < budget:
        n = min(_BATCH, int(budget) - used)
        progress = used / budget
        seeds = rng_env.integers(2**40, 2**62, size=n, dtype=np.int64)
        draws = rng_act.random((n, 10))
        scripts = np.zeros(n, dtype=np.int64)
        if nfsp:
            dp, ap = d.policy(progress), a.policy(progress)
        else:
            scripts[:] = rng_act.integers(6, size=n)
            script_counts += np.bincount(scripts, minlength=6)
            dp = ap = d.policy()
        nodes, actions, utility = _rollout(
            ip, fp, meta, probs, seeds, draws, scripts, nfsp,
            defender.edge, defender.masks, dp, other.edge, other.masks, ap)
        used += len(utility)
        if nfsp:
            d.learn(nodes[0], actions[0], utility, draws[:, 8], progress)
            a.learn(nodes[1], actions[1], -utility, draws[:, 9], progress)
        else:
            d.learn(nodes[0], actions[0], utility, dp, progress)

    stats = dict(method=method, used=used, seed=int(seed), batch=_BATCH,
                 hidden_units=_WIDTH, activation="tanh", optimizer="Adam",
                 defender_utility="8*(0.875-J/Jmax)", gamma=1,
                 defender_histories=len(defender.keys))
    if nfsp:
        stats.update(policy="supervised average", anticipatory=_ETA,
                     epsilon=[.16, .02], replay_capacity=_REPLAY,
                     reservoir_capacity=_RESERVOIR, minibatch=_MINIBATCH,
                     updates_per_batch=_UPDATES, target_interval=_TARGET_INTERVAL,
                     learning_rate=[.002, .0005], defender=d.stats(), opponent=a.stats())
        return defender.export(d.average), other.export(a.average), stats
    stats.update(policy="stochastic final actor", mixture="iid uniform S1-S6",
                 scenario_counts=script_counts.tolist(), decisions=d.decisions,
                 epochs=_EPOCHS, clip=.2, gae_lambda=1, minibatch=_PPO_MINIBATCH,
                 actor_updates=d.actor.steps, critic_updates=d.critic.steps,
                 learning_rate=[.002, .0002], entropy=[.01, .001])
    return defender.export(d.actor), None, stats
