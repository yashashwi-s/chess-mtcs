const { Chess } = require('chess.js');
const g = new Chess();
console.log(g.move({from: 'e2', to: 'e4'}));
console.log(g.move({from: 'g8', to: 'f6'}));
console.log(g.move({from: 'b1', to: 'c3'}));
