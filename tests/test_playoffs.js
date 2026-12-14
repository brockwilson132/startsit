// Run: node tests/test_playoffs.js   (also runs in GitHub Actions before every update)
// Checks the playoff-race engine in app.html (poRace) on small made-up leagues where the answer is known by hand.
const fs = require('fs'), path = require('path'), assert = require('assert');
const html = fs.readFileSync(path.join(__dirname, '..', 'app.html'), 'utf8');
const a = html.indexOf('/* ---------- playoff race'), b = html.indexOf("/* the league's remaining schedule");
assert(a > 0 && b > a, 'playoff engine block not found in app.html');
const { poRace } = new Function(html.slice(a, b) + '\nreturn {poRace};')();

// helpers: n wins for `w` over `l`, each scoring pts (loser 0)
const beats = (w, l, n, pts) => Array.from({ length: n }, () => ({ a: w, b: l, sa: pts, sb: 0, w: 'HOME' }));
const game = (p, a, b, ma = 100, mb = 100) => ({ p, a, b, ma, va: 400, mb, vb: 400 });
const byId = R => Object.fromEntries(R.teams.map(t => [t.id, t]));
let n = 0; const ok = (c, m) => { assert(c, m); n++; };

// 1. Four teams, two spots, last week. A 2-0, B 1-1, C 1-1, D 0-2; left: A-D, B-C.
{
  const R = poRace({ teams: ['A', 'B', 'C', 'D'], spots: 2, byes: 0, rule: 'pf', seed: 1, sims: 4000,
    played: [...beats('A', 'B', 1, 100), ...beats('A', 'C', 1, 100), ...beats('B', 'D', 1, 100), ...beats('C', 'D', 1, 100)],
    left: [game(3, 'A', 'D'), game(3, 'B', 'C')] });
  const T = byId(R);
  ok(R.exact, 'two games should be solved exactly');
  ok(T.A.clinched && T.A.odds === 1, 'A has clinched');
  ok(T.D.elim && T.D.odds === 0, 'D is eliminated');
  ok(T.B.need.winIn && T.B.need.winIn[0].length === 0, 'B clinches with a win');
  ok(T.B.need.lossOut && T.B.need.lossOut[0].length === 0, 'B is eliminated with a loss');
  ok(Math.abs(T.B.odds - 0.5) < 0.05 && Math.abs(T.B.odds + T.C.odds - 1) < 1e-9, 'B and C split the last spot evenly');
  ok(T.B.ifWin === 1 && T.B.ifLoss === 0, 'B: odds with a win 100%, with a loss 0%');
}

// 2. Six teams, two spots, last week, points-for gaps big enough to settle ties.
//    Wins: A 3, B 2, C 2, D 2, E 0, F 0. PF: B 1000 > A 800 > D 600 > C 400. Left: A-E, B-F, C-D.
//    C wins and still needs B to lose; B is in with a win.
{
  const R = poRace({ teams: ['A', 'B', 'C', 'D', 'E', 'F'], spots: 2, byes: 0, rule: 'pf', seed: 2, sims: 4000,
    played: [...beats('A', 'E', 3, 800 / 3), ...beats('B', 'F', 2, 500), ...beats('C', 'E', 2, 200), ...beats('D', 'F', 2, 300)],
    left: [game(4, 'A', 'E'), game(4, 'B', 'F'), game(4, 'C', 'D')] });
  const T = byId(R);
  ok(T.B.need.winIn && T.B.need.winIn[0].length === 0, 'B clinches with a win');
  const c = T.C.need;
  ok(c.winIn && c.winIn.length === 1 && c.winIn[0].length === 1 && c.winIn[0][0].lose === 'B', 'C clinches with a win and a B loss');
  ok(c.lossOut && c.lossOut[0].length === 0, 'C is eliminated with a loss');
  ok(c.winOut && c.winOut[0][0].win === 'B', 'C is out even with a win if B wins');
  ok(T.E.elim && T.F.elim, 'winless teams are out');
  ok(T.A.clinched, 'A has clinched: at worst 3 wins, and only B can pass it on points');
  const sum = R.teams.reduce((s, t) => s + t.odds, 0);
  ok(Math.abs(sum - 2) < 1e-9, 'odds add up to the number of spots');
}

// 3. Head-to-head leagues never call a tied race settled; byes are tracked.
{
  const R = poRace({ teams: ['A', 'B', 'C', 'D', 'E', 'F'], spots: 4, byes: 2, rule: 'h2h', seed: 3, sims: 3000,
    played: [...beats('A', 'B', 1, 120), ...beats('C', 'D', 1, 110), ...beats('E', 'F', 1, 90)],
    left: [game(2, 'A', 'C', 130, 90), game(2, 'B', 'E'), game(2, 'D', 'F'), game(3, 'A', 'D'), game(3, 'B', 'F'), game(3, 'C', 'E')] });
  ok(R.exact && R.periods === 2, 'six games over two weeks solved exactly');
  const byes = R.teams.reduce((s, t) => s + t.bye, 0);
  ok(Math.abs(byes - 2) < 1e-9, 'bye odds add up to the number of byes');
  const T = byId(R);
  ok(T.A.odds > T.F.odds, 'the stronger, winning team has better odds');
  ok(T.A.ifWin >= T.A.ifLoss, 'a win never hurts');
}

// 4. Too many games to list: falls back to odds plus a safe clinch/elimination bound.
{
  const ids = 'ABCDEFGHIJKL'.split(''), left = [];
  for (let p = 10; p <= 13; p++) for (let k = 0; k < 6; k++) left.push(game(p, ids[k], ids[11 - k]));
  const R = poRace({ teams: ids, spots: 6, byes: 2, rule: 'pf', seed: 4, sims: 2000,
    played: [...beats('A', 'L', 9, 120)], left });
  ok(!R.exact && R.games === 24, '24 games uses simulation only');
  ok(R.teams.every(t => t.need === null), 'no week-by-week scenarios without exact solving');
  ok(byId(R).A.clinched, 'A at 9-0 with 4 to play has clinched (bound)');
}

// 5. Regular season over: ESPN's seeds decide who is in.
{
  const R = poRace({ teams: ['A', 'B', 'C'], spots: 2, byes: 0, rule: 'pf', seeds: { A: 2, B: 1, C: 3 },
    played: [...beats('A', 'C', 1, 100), ...beats('B', 'C', 1, 90)], left: [] });
  const T = byId(R);
  ok(T.B.seed === 1 && T.A.seed === 2 && T.A.clinched && T.C.elim && R.games === 0, 'final standings follow ESPN seeds');
}

console.log(`playoff race: ${n} checks passed`);
