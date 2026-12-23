library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity internal_ternary_sum is
    generic (W, NEGATE0, NEGATE1, NEGATE2 : integer);
    port (
        a, b, c : in std_logic_vector(W-1 downto 0);
        result  : out std_logic_vector(W-1 downto 0)
    );
end entity;

architecture rtl of internal_ternary_sum is
    signal x, y, z : signed(W-1 downto 0);
begin
    x <= -signed(a) when NEGATE0 = 1 else signed(a);
    y <= -signed(b) when NEGATE1 = 1 else signed(b);
    z <= -signed(c) when NEGATE2 = 1 else signed(c);
    result <= std_logic_vector(x + y + z);
end architecture;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ternary_adder is
    generic (
        BW_INPUT0 : integer := 32;
        SIGNED0   : integer := 0;
        NEGATE0   : integer := 0;
        PAD0      : integer := 0;
        BW_INPUT1 : integer := 32;
        SIGNED1   : integer := 0;
        NEGATE1   : integer := 0;
        PAD1      : integer := 0;
        BW_INPUT2 : integer := 32;
        SIGNED2   : integer := 0;
        NEGATE2   : integer := 0;
        PAD2      : integer := 0;
        BW_OUT    : integer := 32;
        DROP_LSBS : integer := 0
    );
    port (
        in0    : in  std_logic_vector(BW_INPUT0-1 downto 0);
        in1    : in  std_logic_vector(BW_INPUT1-1 downto 0);
        in2    : in  std_logic_vector(BW_INPUT2-1 downto 0);
        result : out std_logic_vector(BW_OUT-1 downto 0)
    );
end entity ternary_adder;

architecture rtl of ternary_adder is
    function max2(lhs : integer; rhs : integer) return integer is
    begin
        if lhs > rhs then
            return lhs;
        else
            return rhs;
        end if;
    end function;

    function min2(lhs : integer; rhs : integer) return integer is
    begin
        if lhs < rhs then
            return lhs;
        else
            return rhs;
        end if;
    end function;

    function align_term(inp : std_logic_vector; is_signed : integer; right_pad : integer; out_bw : integer)
        return std_logic_vector is
        variable ret : std_logic_vector(out_bw-1 downto 0);
    begin
        if is_signed = 1 then
            ret := std_logic_vector(shift_left(resize(signed(inp), out_bw), right_pad));
        else
            ret := std_logic_vector(shift_left(resize(unsigned(inp), out_bw), right_pad));
        end if;
        return ret;
    end function;

    -- Only one non-negated operand may contribute below START.
    function sum_start return integer is
    begin
        if NEGATE0 = 0 and PAD0 < PAD1 and PAD0 < PAD2 then
            return min2(PAD1, PAD2);
        elsif NEGATE1 = 0 and PAD1 < PAD0 and PAD1 < PAD2 then
            return min2(PAD0, PAD2);
        elsif NEGATE2 = 0 and PAD2 < PAD0 and PAD2 < PAD1 then
            return min2(PAD0, PAD1);
        end if;
        return 0;
    end function;

    constant START           : integer := sum_start;
    constant OUT_HIGH_ABS    : integer := DROP_LSBS + BW_OUT - 1;
    constant MAX_TERM_BW     : integer := max2(max2(BW_INPUT0 + PAD0, BW_INPUT1 + PAD1), BW_INPUT2 + PAD2);
    constant EXT_BW          : integer := max2(MAX_TERM_BW, BW_OUT + DROP_LSBS);

    signal a, b, c, accum : std_logic_vector(EXT_BW-1 downto 0);
begin
    a <= align_term(in0, SIGNED0, PAD0, EXT_BW);
    b <= align_term(in1, SIGNED1, PAD1, EXT_BW);
    c <= align_term(in2, SIGNED2, PAD2, EXT_BW);

    lowcopy: if START > 0 generate
        accum(START-1 downto 0) <= a(START-1 downto 0) or b(START-1 downto 0) or c(START-1 downto 0);
    end generate;

    adder: entity work.internal_ternary_sum
        generic map(EXT_BW-START, NEGATE0, NEGATE1, NEGATE2)
        port map(a(EXT_BW-1 downto START), b(EXT_BW-1 downto START),
                 c(EXT_BW-1 downto START), accum(EXT_BW-1 downto START));
    result <= accum(OUT_HIGH_ABS downto DROP_LSBS);
end architecture rtl;
