// L-angle.geo - mf_solver 用リファレンスジオメトリスクリプト

// メッシュの粗さ (節点サイズ [mm])
lc = 2.0;

// 1. L字断面の輪郭定義 (Z = 0 mm 平面)
Point(1) = {0,   0,   0, lc};
Point(2) = {40,  0,   0, lc};
Point(3) = {40,  10,  0, lc};
Point(4) = {10,  10,  0, lc};
Point(5) = {10,  100, 0, lc};
Point(6) = {0,   100, 0, lc};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};
Line(5) = {5, 6};
Line(6) = {6, 1};

Curve Loop(1) = {1, 2, 3, 4, 5, 6};
Plane Surface(1) = {1};

// 2. Z方向に 100 mm 押し出して3Dソリッド化
v[] = Extrude {0, 0, 100} { Surface{1}; };

// 3. 境界条件の設定 (Physical Surface)
// msh_parser.rs が文字列 "Fix" と "Load" を自動判定します
Physical Surface("Fix")  = {1};     // 固定端 (Z = 0 mm 面)
Physical Surface("Load") = {v[0]};  // 荷重面 (Z = 100 mm 面)
Physical Volume("Domain") = {v[1]}; // 解析領域 (3Dソリッド)

// 4. 要素次数の指定 (2次要素 = Tet10)
Mesh.ElementOrder = 2;
