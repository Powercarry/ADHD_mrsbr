function pooled(dataDir)
    % Use the same outer splits and edge order as M1_cov.
    if nargin < 1
        dataDir = pwd;
    end
    F = load(fullfile(dataDir, 'rest_1_mats.mat'), 'rest_1_mats');
    scores = load(fullfile(dataDir, 'propertise.mat'), 'propertise');
    Z = load(fullfile(dataDir, 'control.mat'), 'control');
    C = double(Z.control);
    propertise = double(scores.propertise);
    N = size(propertise, 1);
    assert(isequal(size(C), [N 5]) && size(propertise, 2) == 3, 'Check the five covariates and three targets.');
    assert(isequal(size(F.rest_1_mats), [268 268 N]), 'Check Dataset 1 FC dimensions.');
    v = reshape(F.rest_1_mats, [], N);
    ids = find(triu(true(268), 1));
    X = double(v(ids, :).');
    clear F v;
    fold = zeros(N - 1, N);
    rng(2026, 'twister');
    for i = 1:N
        fold(:, i) = mod(randperm(N - 1)' - 1, 10) + 1;
    end
    P = [.05 .01 .005 .001 .0005 .0001];
    L = logspace(-5, 6, 111);
    names = {'Fun_Seeking', 'Reward_Responsivity', 'Drive'};
    for t = 1:3
        y = propertise(:, t);
        target = names{t};
        fprintf('%s\n', target);
        cpm = zeros(N, 6);
        ridge = zeros(N, 111, 6);
        matched = cpm;
        bestL = cpm;
        num = cpm;
        baseline = zeros(N, 1);
        for i = 1:N
            tr = find((1:N)' ~= i);
            x = X(tr, :);
            c = C(tr, :);
            a = y(tr);
            baseline(i) = [1 C(i, :)] * pinv([ones(N - 1, 1) c]) * a;
            [r, p] = partialcorr(x, a, c);
            for h = 1:6
                idx = find(p <= P(h));
                num(i, h) = numel(idx);
                S = [sum(X(:, p <= P(h) & r > 0), 2), sum(X(:, p <= P(h) & r < 0), 2)];
                cpm(i, h) = cpmFit(S(tr, :), c, a, S(i, :), C(i, :));
                f = x(:, idx);
                [~, ridge(i, :, h)] = ridgeGrid(f, a, c, X(i, idx), C(i, :), L);
                oof = zeros(N - 1, 111);
                for k = 1:10
                    b = fold(:, i) == k;
                    [~, oof(b, :)] = ridgeGrid(f(~b, :), a(~b), c(~b, :), f(b, :), c(b, :), L);
                end
                [~, j] = min(mean((oof - a).^2, 1));
                matched(i, h) = ridge(i, j, h);
                bestL(i, h) = L(j);
            end
        end
        save(fullfile(dataDir, [target '.mat']), 'cpm', 'ridge', 'matched', 'bestL', 'y', 'baseline', 'P', 'L', 'fold', 'num');
    end
end

function [plain, aug] = ridgeGrid(x, y, c, xt, ct, L)
    n = numel(y);
    nt = size(xt, 1);
    s = std(x, 0, 1);
    keep = s > 0;
    D = [ones(n, 1) c];
    Dt = [ones(nt, 1) ct];
    W = Dt * pinv(D);
    if ~any(keep)
        plain = repmat(mean(y), nt, numel(L));
        aug = repmat(W * y, 1, numel(L));
        return
    end
    mu = mean(x(:, keep), 1);
    Z = (x(:, keep) - mu) ./ s(keep);
    Zt = (xt(:, keep) - mu) ./ s(keep);
    G = Z * Z.';
    Gt = Zt * Z.';
    plain = mean(y) + solvePath(G, Gt, y - mean(y), L);
    % R*Z and Zt-W*Z are residualized FC. W*y is the covariate-only prediction.
    R = eye(n) - D * pinv(D);
    aug = W * y + solvePath(R * G * R.', (Gt - W * G) * R.', R * y, L);
end

function p = solvePath(G, Gt, y, L)
    [U, E] = eig((G + G.') / 2);
    d = max(diag(E), 0);
    % Positive lambda keeps the linear system invertible even for rank-deficient FC.
    p = (Gt * U) * ((U.' * y) ./ (d + numel(y) * L));
end

function pred = cpmFit(s, c, y, st, ct)
    % Positive and negative edge sums enter the same regression.
    keep = max(s, [], 1) > min(s, [], 1);
    D = [ones(size(c, 1), 1) c s(:, keep)];
    pred = [1 ct st(:, keep)] * (pinv(D) * y);
end
