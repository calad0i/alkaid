`timescale 1ns / 1ps


module ternary_adder #(
    parameter BW_INPUT0 = 32,
    parameter SIGNED0 = 0,
    parameter NEGATE0 = 0,
    parameter PAD0 = 0,
    parameter BW_INPUT1 = 32,
    parameter SIGNED1 = 0,
    parameter NEGATE1 = 0,
    parameter PAD1 = 0,
    parameter BW_INPUT2 = 32,
    parameter SIGNED2 = 0,
    parameter NEGATE2 = 0,
    parameter PAD2 = 0,
    parameter BW_OUT = 32,
    parameter DROP_LSBS = 0
) (
    input [BW_INPUT0-1:0] in0,
    input [BW_INPUT1-1:0] in1,
    input [BW_INPUT2-1:0] in2,
    output [BW_OUT-1:0] out
);

  function integer max2;
    input integer lhs;
    input integer rhs;
    begin
      max2 = (lhs > rhs) ? lhs : rhs;
    end
  endfunction

  function integer min2;
    input integer lhs;
    input integer rhs;
    begin
      min2 = (lhs < rhs) ? lhs : rhs;
    end
  endfunction

  // Only one non-negated operand may contribute below START.
  localparam START = (NEGATE0 == 0 && PAD0 < PAD1 && PAD0 < PAD2) ? min2(PAD1, PAD2) :
                     (NEGATE1 == 0 && PAD1 < PAD0 && PAD1 < PAD2) ? min2(PAD0, PAD2) :
                     (NEGATE2 == 0 && PAD2 < PAD0 && PAD2 < PAD1) ? min2(PAD0, PAD1) : 0;
  localparam OUT_HIGH_ABS = DROP_LSBS + BW_OUT - 1;
  localparam MAX_TERM_BW = max2(max2(BW_INPUT0 + PAD0, BW_INPUT1 + PAD1), BW_INPUT2 + PAD2);
  localparam EXT_BW = max2(MAX_TERM_BW, BW_OUT + DROP_LSBS);

  wire [EXT_BW-1:0] a = {{(EXT_BW-BW_INPUT0-PAD0){(SIGNED0 == 1) ? in0[BW_INPUT0-1] : 1'b0}}, in0, {PAD0{1'b0}}};
  wire [EXT_BW-1:0] b = {{(EXT_BW-BW_INPUT1-PAD1){(SIGNED1 == 1) ? in1[BW_INPUT1-1] : 1'b0}}, in1, {PAD1{1'b0}}};
  wire [EXT_BW-1:0] c = {{(EXT_BW-BW_INPUT2-PAD2){(SIGNED2 == 1) ? in2[BW_INPUT2-1] : 1'b0}}, in2, {PAD2{1'b0}}};

  // verilator lint_off UNUSEDSIGNAL
  wire [EXT_BW-1:0] accum;
  // verilator lint_on UNUSEDSIGNAL
  generate
    if (START > 0) begin : lowcopy
      assign accum[START-1:0] = a[START-1:0] | b[START-1:0] | c[START-1:0];
    end
  endgenerate

  _ternary_sum #(EXT_BW-START, NEGATE0, NEGATE1, NEGATE2) adder (
      a[EXT_BW-1:START], b[EXT_BW-1:START], c[EXT_BW-1:START], accum[EXT_BW-1:START]
  );
  assign out = accum[OUT_HIGH_ABS:DROP_LSBS];
endmodule

// verilator lint_off DECLFILENAME
module _ternary_sum #(
// verilator lint_on DECLFILENAME
    parameter W = 32,
    parameter NEGATE0 = 0,
    parameter NEGATE1 = 0,
    parameter NEGATE2 = 0
) (
    input signed [W-1:0] a, b, c,
    output signed [W-1:0] result
);
  wire signed [W-1:0] x = (NEGATE0 == 1) ? -a : a;
  wire signed [W-1:0] y = (NEGATE1 == 1) ? -b : b;
  wire signed [W-1:0] z = (NEGATE2 == 1) ? -c : c;
  assign result = x + y + z;
endmodule
